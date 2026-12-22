# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`TreeVerifyMixin`: the hooks with which a model state verifies draft trees
along the parents of the runner, and the commit of the accepted path that the
speculator calls from `commit_spec_tree`. The hooks and the commit are first
called one by one on stand-in batches, and flags, tables and recorded calls
are compared. A whole step then runs with the runner's tree inputs and its
tree sampler, and the acceptance kernel of that sampler runs on the trees of
each size: the results are node indices and token ids, so they are compared
exactly. The tree kernels of the target are tested with the model
(`tests/models/nemotron_h`)."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from tests.models.nemotron_h.utils import (
    CHAIN,
    ENUMERATED_NUM_NODES,
    SAMPLED_NUM_NODES,
    STAR,
    requires_cuda,
    root_path,
    trees_of,
)
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.layers.attention import Attention
from vllm.sampling_params import SamplingParams
from vllm.triton_utils import triton
from vllm.v1.worker.gpu.input_batch import InputBuffers, SpecTreeInputs
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.spec_decode.tree_rejection_sampler import (
    TreeRejectionSampler,
    _tree_accept_kernel,
)
from vllm.v1.worker.gpu.spec_decode.tree_utils.commit import KeyValueCommit, MambaCommit
from vllm.v1.worker.gpu.spec_decode.tree_utils.tree import TreeState
from vllm.v1.worker.gpu.spec_decode.tree_utils.verify_state import TreeVerifyMixin
from vllm.v1.worker.gpu.states import RequestState

VOCAB = 64
# Its deepest root path, 0-2-3-5-7, is not a prefix of the node order.
TREE = (-1, 0, 0, 2, 2, 3, 3, 5)
# The model state is tested on trees of this size: the server of the tests
# drafts 7 tokens.
NUM_NODES = len(TREE)
# The committed context of the request before the step.
CONTEXT_LEN = 500
LAYERS = ("mixer", "attn")

# Steps of one request by name: the rows of the step and the batch fields
# that differ from those of a decode step of the pending token and its
# drafts.
STEPS = {
    # What the runner sends to the uniform 8-row decode graph: a tree step.
    "decode": (NUM_NODES, {}),
    # A prompt tail padded with placeholder drafts, which runs as a decode.
    "padded_prompt_tail": (NUM_NODES, {"has_prefill": True}),
    # Graph capture and other dummy batches.
    "no_drafts": (NUM_NODES, {"num_draft_tokens": 0}),
    # An 8-token prompt chunk has the shape of a decode step, and the
    # attention metadata builder counts it as one.
    "prompt_chunk": (
        NUM_NODES,
        {"has_prefill": True, "decode_graph_eligible": False, "num_draft_tokens": 0},
    ),
    # The last 5 tokens of a prompt with 3 placeholder drafts.
    "prompt_chunk_with_drafts": (
        NUM_NODES,
        {"has_prefill": True, "decode_graph_eligible": False, "num_draft_tokens": 3},
    ),
    # Fewer rows than the tree has nodes.
    "short_step": (5, {}),
}


def make_input_batch(tokens, device, **fields):
    """InputBatch fields of one request whose rows are `tokens`, behind
    `CONTEXT_LEN` tokens: a decode step of the pending token and its drafts
    unless `fields` say otherwise."""
    num_rows = len(tokens)
    seq_lens = torch.full((1,), CONTEXT_LEN + num_rows, dtype=torch.int32)
    row_bounds = torch.tensor([0, num_rows], dtype=torch.int32, device=device)
    batch = SimpleNamespace(
        num_reqs=1,
        num_reqs_after_padding=1,
        num_tokens=num_rows,
        num_scheduled_tokens=np.full(1, num_rows, dtype=np.int32),
        num_draft_tokens=num_rows - 1,
        has_prefill=False,
        decode_graph_eligible=True,
        input_ids=torch.tensor(tokens, dtype=torch.int32, device=device),
        positions=CONTEXT_LEN + torch.arange(num_rows, device=device),
        logits_indices=torch.arange(num_rows, device=device),
        idx_mapping=torch.zeros(1, dtype=torch.int64, device=device),
        idx_mapping_np=np.zeros(1, dtype=np.intp),
        expanded_idx_mapping=torch.zeros(num_rows, dtype=torch.int64, device=device),
        expanded_local_pos=torch.arange(num_rows, dtype=torch.int32, device=device),
        query_start_loc=row_bounds,
        cu_num_logits=row_bounds.clone(),
        cu_num_logits_np=np.array([0, num_rows], dtype=np.int32),
        seq_lens=seq_lens.to(device),
        seq_lens_cpu_upper_bound=seq_lens,
        # Set by the runner: the parents it verifies the step along and the
        # path that its tree sampler accepted.
        spec_tree_parents=None,
        spec_tree_path=None,
    )
    vars(batch).update(fields)
    return batch


def make_step(name, parents=None, device="cpu"):
    """The batch of the step `name` of `STEPS`, with the parents that the
    runner hands it, if any."""
    num_rows, fields = STEPS[name]
    input_batch = make_input_batch([0] * num_rows, torch.device(device), **fields)
    if parents is not None:
        input_batch.spec_tree_parents = torch.tensor(
            [parents], dtype=torch.int32, device=device
        )
    return input_batch


class StandInMixer(nn.Module):
    """A Mamba2 mixer as `TreeVerifyMixin` sees it: a tree layer with a
    conv-state and an SSM-state cache."""

    def __init__(self):
        super().__init__()
        self.use_replayssm = False
        self.kv_cache = (torch.zeros(1), torch.zeros(1))

    def bind_tree(self, tree):
        pass


class StandInAttention(Attention):
    """An attention layer whose backend implementation is a tree layer."""

    def __init__(self):
        nn.Module.__init__(self)
        self.kv_cache = torch.zeros(1)
        self.impl = SimpleNamespace(bind_tree=lambda tree: None)


def make_server():
    """Server configuration and target model of one Mamba2 and one attention
    layer, named `LAYERS`, as the fields that the tree verification of the
    model state reads."""
    model = nn.Module()
    model.mixer = StandInMixer()
    model.attn = StandInAttention()
    vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=1),
        speculative_config=SimpleNamespace(num_speculative_tokens=NUM_NODES - 1),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
            static_forward_context={"mixer": model.mixer, "attn": model.attn},
        ),
    )
    return vllm_config, model


class BaseState(DefaultModelState):
    """The model state that the mixin is placed before, as far as the hooks
    in which the mixin calls it and `postprocess_state`, which the mixin
    leaves to it. The two hooks around the forward append their call to
    `events`; `base_metadata` is what `prepare_attn` builds; the hidden
    states of the model are its logits."""

    def preprocess_state(self, *args):
        self.events.append(("preprocess_state", *args))

    def prepare_attn(self, *args, **kwargs):
        return self.base_metadata

    def compute_sample_logits(self, hidden_states):
        return hidden_states

    def postprocess_state(self, *args):
        self.events.append(("postprocess_state", *args))


class ModelState(TreeVerifyMixin, BaseState):
    """The bases in the order of those of the model state of Nemotron-H."""


def make_model_state(events, device="cpu"):
    """A model state of the server of `make_server`, without its constructor:
    the fields that its tree verification and `BaseState` read."""
    model_state = object.__new__(ModelState)
    model_state.vllm_config, model_state.model = make_server()
    model_state.device = torch.device(device)
    model_state.events = events
    model_state.base_metadata = dict.fromkeys(LAYERS)
    model_state.bind_tree_layers()
    return model_state


def run_prepare_attn(model_state, input_batch):
    """Call `prepare_attn` as the runner does before the forward. Returns the
    slot mappings of the step, as for a cache group per layer."""
    slot_mappings = torch.zeros(
        (len(LAYERS), input_batch.num_tokens),
        dtype=torch.int64,
        device=model_state.device,
    )
    attn_metadata = model_state.prepare_attn(
        input_batch, CUDAGraphMode.FULL, (), slot_mappings, [], SimpleNamespace()
    )
    # The hook returns what the base built.
    assert attn_metadata is model_state.base_metadata
    return slot_mappings


def accept(input_batch, path):
    """What the tree sampler of the runner leaves when the request accepts
    `path`: the path in the sampler's buffer, whose entries from the length
    of the path on are the identity. Returns the number of sampled tokens."""
    rows = [*path, *range(len(path), NUM_NODES)]
    input_batch.spec_tree_path = torch.tensor([rows], dtype=torch.int32)
    return torch.tensor([len(path)], dtype=torch.int32)


def names(events):
    return [name for name, *_ in events]


def assert_same_objects(actual, expected):
    assert len(actual) == len(expected)
    for got, want in zip(actual, expected):
        assert got is want


@pytest.fixture
def events(monkeypatch):
    """What a step calls behind the mixin, in the order of the calls: the
    hooks of `BaseState` and the commits of the accepted path, each as its
    name and its arguments. The commits move rows of the caches of the
    layers, which the stand-in layers do not have, so they are recorded and
    not run."""
    calls = []
    for commit_cls in (KeyValueCommit, MambaCommit):
        monkeypatch.setattr(
            commit_cls,
            "commit",
            lambda self, *step: calls.append((type(self).__name__, *step)),
        )
    return calls


@pytest.fixture
def prepared(monkeypatch):
    """`TreeState.prepare_step` is a kernel: for the tests on the host its
    calls are recorded, each as the parents it is called on and its
    argument."""
    calls = []
    monkeypatch.setattr(
        TreeState,
        "prepare_step",
        lambda self, seq_lens: calls.append((self.parent.tolist(), seq_lens)),
    )
    return calls


def test_bind_tree_layers_refuses_a_layer_that_verifies_no_trees():
    """The runner verifies a tree step along the tree whatever a layer
    computes, so every layer of the target with a cache must be a tree layer.
    A model with a stock attention layer is refused when the model state is
    built: the error counts the tree layers and names the class of the
    other."""
    model_state = object.__new__(ModelState)
    model_state.vllm_config, model_state.model = make_server()
    model_state.device = torch.device("cpu")
    # The backend implementation of a stock attention layer binds no tree.
    model_state.model.attn.impl = SimpleNamespace()

    with pytest.raises(ValueError) as error:
        model_state.bind_tree_layers()

    message = str(error.value)
    assert message.startswith("tree verification requires a target model")
    assert "1 tree layers and these others: ['SimpleNamespace']" in message


def test_custom_sampler_turns_the_fused_samplers_off_and_returns_the_base_result(
    monkeypatch,
):
    """`custom_sampler` gets the sampler that the runner then hands to its
    tree sampler. It turns the two fused top-k / top-p samplers of that
    sampler off, writes nothing else, and returns what the base returns:
    None for the stock model states, which keeps the runner's samplers, as
    the runner requires of a server that drafts trees. A base with samplers
    of its own is asked with the same sampler, and its answer is returned."""
    model_state = make_model_state([])
    flags_off = {"use_flashinfer": False, "use_xpu_sampler": False}
    sampler = SimpleNamespace(use_flashinfer=True, use_xpu_sampler=True)

    assert model_state.custom_sampler(sampler) is None

    assert vars(sampler) == flags_off

    own_samplers = (SimpleNamespace(), None)
    asked = []
    monkeypatch.setattr(
        BaseState,
        "custom_sampler",
        lambda self, sampler: asked.append(sampler) or own_samplers,
    )
    sampler = SimpleNamespace(use_flashinfer=True, use_xpu_sampler=True)

    assert model_state.custom_sampler(sampler) is own_samplers

    assert_same_objects(asked, [sampler])
    assert vars(sampler) == flags_off


@pytest.mark.parametrize("fused_sampler", ["use_flashinfer", "use_xpu_sampler"])
def test_stock_sampler_draws_with_no_fused_sampler_after_custom_sampler(
    fused_sampler,
):
    """`custom_sampler` writes two attributes of the stock `Sampler` by
    name, so the names are held here against `Sampler.sample` itself. With
    either fused sampler on, `Sampler.sample` asks for a fused draw of a
    request without a seed that sets `top_p`, a draw that no proposer can
    predict; after the hook it asks for a draw with the keyed noise.

    The sampler is built without its constructor, which needs a GPU, as the
    fields that `Sampler.sample` reads up to the draw: a flag under another
    name, or one flag more, is a field that is missing here."""
    model_state = make_model_state([])
    batch = make_input_batch([0] * NUM_NODES, torch.device("cpu"))
    row_top_p = torch.full((NUM_NODES,), 0.95)
    fused_draws = []

    def sample_random(
        logits, expanded_idx_mapping, idx_mapping_np, pos, top_k, top_p, use_fused
    ):
        fused_draws.append(use_fused)
        return logits, logits

    sampler = object.__new__(Sampler)
    # What comes before and after the choice of the draw is not run.
    sampler.apply_sampling_params = lambda logits, *args, **kwargs: logits
    sampler._sample_random = sample_random
    # One request that is not greedy, sets `top_p` and has no seed of its own.
    sampler.sampling_states = SimpleNamespace(
        get_top_k_top_p=lambda expanded_idx_mapping, idx_mapping_np: (None, row_top_p),
        any_greedy=lambda idx_mapping_np: False,
        any_explicit_seed=lambda idx_mapping_np: False,
    )
    sampler.use_flashinfer = fused_sampler == "use_flashinfer"
    sampler.use_xpu_sampler = fused_sampler == "use_xpu_sampler"

    def sample():
        sampler.sample(
            torch.zeros(NUM_NODES, VOCAB),
            batch.expanded_idx_mapping,
            batch.idx_mapping,
            batch.idx_mapping_np,
            batch.positions,
            batch.input_ids,
            batch.expanded_local_pos,
            batch.seq_lens_cpu_upper_bound.numpy(),
        )

    sample()
    assert fused_draws == [True]

    assert model_state.custom_sampler(sampler) is None

    sample()
    assert fused_draws == [True, False]


@pytest.mark.parametrize(
    ("cudagraph_mode", "accepted"),
    [
        pytest.param(CUDAGraphMode.FULL_AND_PIECEWISE, True, id="FULL_AND_PIECEWISE"),
        pytest.param(CUDAGraphMode.FULL_DECODE_ONLY, True, id="FULL_DECODE_ONLY"),
        # A FULL graph of every step, and no FULL graph of the decode steps.
        pytest.param(CUDAGraphMode.FULL, False, id="FULL"),
        pytest.param(CUDAGraphMode.PIECEWISE, False, id="PIECEWISE"),
        pytest.param(CUDAGraphMode.NONE, False, id="NONE"),
    ],
)
def test_initialize_kv_cache_binds_the_commits_under_full_decode_graphs_only(
    monkeypatch, events, cudagraph_mode, accepted
):
    """Tree steps are validated with FULL CUDA graphs of the decode steps and
    of no other step. `initialize_kv_cache` refuses any other graph mode by
    its name and binds nothing. Under the two modes it accepts, it hands each
    commit the caches of its layers, the key/value rows first."""
    bound = []
    for commit_cls in (KeyValueCommit, MambaCommit):
        monkeypatch.setattr(
            commit_cls,
            "bind_kv_caches",
            lambda self, *args: bound.append((type(self).__name__, *args)),
        )
    model_state = make_model_state(events)
    model_state.vllm_config.compilation_config.cudagraph_mode = cudagraph_mode
    kv_cache_config = SimpleNamespace()

    if not accepted:
        with pytest.raises(ValueError, match=f"got {cudagraph_mode.name}:"):
            model_state.initialize_kv_cache(kv_cache_config, SimpleNamespace())
        assert bound == []
        return

    model_state.initialize_kv_cache(kv_cache_config, SimpleNamespace())

    assert names(bound) == ["KeyValueCommit", "MambaCommit"]
    model = model_state.model
    layers = (("attn", model.attn), ("mixer", model.mixer))
    for (_, *args), (name, layer) in zip(bound, layers):
        config, layer_names, kv_caches, *replay = args
        assert replay == ([False] if name == "mixer" else [])
        assert config is kv_cache_config
        assert layer_names == [name]
        assert_same_objects(kv_caches, [layer.kv_cache])


@pytest.mark.parametrize(
    ("num_rows", "fields", "expected"),
    [
        *(pytest.param(*STEPS[name], name == "decode", id=name) for name in STEPS),
        # With the padded prompt tail and the step without drafts above, the
        # four terms of the rule, each the only one that fails.
        pytest.param(
            NUM_NODES,
            {"num_reqs": 2, "num_tokens": 2 * NUM_NODES},
            False,
            id="two_requests",
        ),
        pytest.param(
            NUM_NODES, {"decode_graph_eligible": False}, False, id="no_decode_graph"
        ),
    ],
)
def test_tree_step_is_the_uniform_decode_of_one_request_and_its_drafts(
    num_rows, fields, expected
):
    """`is_tree_step`, the one rule by which every hook decides whether the
    rows of a step are a draft tree: one request, no prefill row, a draft in
    every row but the first, and the runner's rule for the uniform decode
    graph of that many rows."""
    model_state = make_model_state([])
    input_batch = make_input_batch([0] * num_rows, torch.device("cpu"), **fields)

    assert model_state.is_tree_step(input_batch) == expected


@pytest.mark.parametrize(
    ("step", "expected"),
    [
        pytest.param("decode", TREE, id="decode"),
        pytest.param("padded_prompt_tail", CHAIN, id="padded_prompt_tail"),
        pytest.param("prompt_chunk_with_drafts", CHAIN, id="prompt_chunk_with_drafts"),
        pytest.param("short_step", CHAIN, id="short_step"),
        pytest.param("no_drafts", TREE, id="no_drafts"),
        pytest.param("prompt_chunk", TREE, id="prompt_chunk"),
    ],
)
def test_preprocess_state_makes_the_parents_of_other_drafts_the_chain(
    events, step, expected
):
    """The runner reads the parents table of the speculator after
    `preprocess_state` and verifies the drafts of the step along it. The
    table holds the tree of the last proposal: a tree step keeps it, any
    other step with drafts gets the chain, written in place, and a step
    without drafts, which the runner verifies along a chain of its own,
    writes nothing. The base runs with the arguments of the hook."""
    model_state = make_model_state(events)
    parents = torch.tensor([TREE], dtype=torch.int32)
    model_state.bind_tree_parents(parents)
    num_computed_tokens = torch.zeros(1, dtype=torch.int32)
    args = (make_step(step), (), SimpleNamespace(), num_computed_tokens)

    model_state.preprocess_state(*args)

    assert parents.tolist() == [list(expected)]
    assert model_state._tree_parents is parents
    assert names(events) == ["preprocess_state"]
    assert_same_objects(events[0][1:], args)
    # The chain that is written is never written itself.
    assert model_state.tree.chain.tolist() == [list(CHAIN)]


def test_preprocess_state_without_a_parents_table_only_runs_the_base(events):
    """A model state that no speculator handed its table verifies no trees:
    the hook has nothing to make the chain."""
    model_state = make_model_state(events)
    args = (make_step("short_step"), (), SimpleNamespace(), None)

    model_state.preprocess_state(*args)

    assert model_state._tree_parents is None
    assert names(events) == ["preprocess_state"]
    assert_same_objects(events[0][1:], args)


@pytest.mark.parametrize(
    ("step", "parents", "layers_with_metadata", "prepared_parents"),
    [
        # A tree step: the tree that the runner verifies it along.
        pytest.param("decode", TREE, LAYERS, TREE, id="decode"),
        # The tree kernels also verify these two, along the runner's chain:
        # they must not run in the tree that the step before left behind.
        pytest.param(
            "padded_prompt_tail", CHAIN, LAYERS, CHAIN, id="padded_prompt_tail"
        ),
        pytest.param("no_drafts", CHAIN, LAYERS, CHAIN, id="no_drafts"),
        # A batch that carries no parents is verified as the chain.
        pytest.param("no_drafts", None, LAYERS, CHAIN, id="no_parents"),
        pytest.param("prompt_chunk", CHAIN, LAYERS, None, id="prompt_chunk"),
        pytest.param(
            "prompt_chunk_with_drafts",
            CHAIN,
            LAYERS,
            None,
            id="prompt_chunk_with_drafts",
        ),
        pytest.param("short_step", CHAIN, LAYERS, None, id="short_step"),
        # Memory profiling builds no metadata for the Mamba layers.
        pytest.param("no_drafts", CHAIN, ("attn",), None, id="memory_profiling"),
    ],
)
def test_record_tree_step_follows_the_parents_of_the_runner(
    prepared, events, step, parents, layers_with_metadata, prepared_parents
):
    """`active` is the one flag the tree layers read. A replay of the decode
    graph runs the tree kernels whatever the flag says, so it is set with the
    runner's rule for that graph, also for a batch without drafts that has
    the shape of a tree step. On such a step `TreeState.parent`, which the
    tree kernels read, gets a copy of the parents that the runner verifies
    along (`InputBatch.spec_tree_parents`), and only the batch of a tree step
    is kept for the commit. `prepared_parents` is the tree handed to
    `TreeState.prepare_step`, None on a step that the tree kernels do not
    verify, which leaves the tree state alone."""
    model_state = make_model_state(events)
    tree = model_state.tree
    parent_table = tree.parent
    # What an earlier step left behind.
    parent_table.copy_(torch.tensor([STAR]))
    tree.logits = torch.zeros(1)
    model_state._tree_batch = SimpleNamespace()
    input_batch = make_step(step, parents)
    num_rows = input_batch.num_tokens
    slot_mappings = torch.zeros((len(LAYERS), num_rows), dtype=torch.int64)

    model_state.record_tree_step(
        input_batch, dict.fromkeys(layers_with_metadata), slot_mappings
    )

    assert tree.active == (prepared_parents is not None)
    # Nothing of an earlier step is carried over.
    assert tree.logits is None
    assert model_state._tree_batch is (input_batch if step == "decode" else None)
    # The table stays where the tree layers were bound to it.
    assert tree.parent is parent_table
    if prepared_parents is None:
        assert prepared == []
        assert parent_table.tolist() == [list(STAR)]
    else:
        assert len(prepared) == 1
        assert prepared[0][0] == [list(prepared_parents)]
        assert prepared[0][1] is input_batch.seq_lens


def test_record_tree_step_refuses_a_tree_that_the_layers_would_not_follow(
    prepared, events
):
    """The runner verifies a tree step along the speculator's tree whatever
    the model state decides. A tree step whose layers would run as a chain,
    here for lack of metadata of the Mamba2 layer, is an error, not a step
    that is verified wrongly."""
    model_state = make_model_state(events)
    input_batch = make_step("decode", TREE)
    slot_mappings = torch.zeros((len(LAYERS), NUM_NODES), dtype=torch.int64)

    with pytest.raises(AssertionError):
        model_state.record_tree_step(
            input_batch, dict.fromkeys(("attn",)), slot_mappings
        )


@pytest.mark.parametrize(
    ("step", "parents"),
    [
        pytest.param("decode", TREE, id="decode"),
        pytest.param("padded_prompt_tail", CHAIN, id="padded_prompt_tail"),
        pytest.param("no_drafts", CHAIN, id="no_drafts"),
        pytest.param("short_step", CHAIN, id="short_step"),
    ],
)
def test_logits_of_a_tree_step_are_kept_by_reference(prepared, events, step, parents):
    """`compute_sample_logits` returns the logits of the base and, on a tree
    step, leaves the same tensor in `tree.logits`: the runner still masks
    tokens in it in place, and the proposer takes the logits as they were
    sampled from. No other step leaves logits."""
    model_state = make_model_state(events)
    input_batch = make_step(step, parents)
    run_prepare_attn(model_state, input_batch)
    hidden_states = torch.randn(input_batch.num_tokens, VOCAB)

    logits = model_state.compute_sample_logits(hidden_states)

    # The stand-in base returns its argument.
    assert logits is hidden_states
    assert model_state.tree.logits is (logits if step == "decode" else None)


def test_commit_tree_step_commits_the_accepted_path_once_before_the_base(
    monkeypatch, prepared, events
):
    """The step as the runner calls the hooks around its tree sampler. Behind
    the sampler the runner calls the speculator's `commit_spec_tree`, which
    hands the number of sampled tokens to `commit_tree_step`, and only then
    post-processes the model state. When the request accepted a path,
    `commit_tree_step` first leaves in the tree state what the commit and the
    proposer read (the path, the number of accepted drafts, the node tokens
    as int64, the logits), then runs the commit of the key/value rows and
    that of the Mamba2 states with the metadata that the base built and the
    slot mappings that `prepare_attn` was given. `postprocess_state` is the
    hook of the base, which reads the state slot of the accepted position:
    the mixin adds nothing to it, so the step is committed once and the
    proposer finds what the commit left."""
    model_state = make_model_state(events)
    tree = model_state.tree
    # What the tree state holds when a commit runs.
    seen = []

    def commit(self, *step):
        events.append((type(self).__name__, *step))
        seen.append((tree.accepted_path.tolist(), tree.num_accepted_drafts.tolist()))

    for commit_cls in (KeyValueCommit, MambaCommit):
        monkeypatch.setattr(commit_cls, "commit", commit)
    tokens = [7, 11, 13, 17, 19, 23, 29, 31]
    input_batch = make_input_batch(tokens, torch.device("cpu"))
    input_batch.spec_tree_parents = torch.tensor([TREE], dtype=torch.int32)
    slot_mappings = run_prepare_attn(model_state, input_batch)
    logits = model_state.compute_sample_logits(torch.randn(NUM_NODES, VOCAB))
    # Nothing is committed before the runner accepted a path.
    assert not events
    num_sampled = accept(input_batch, [0, 2, 3])
    path = [0, 2, 3, 3, 4, 5, 6, 7]

    model_state.commit_tree_step(num_sampled)

    # The key/value rows, then the Mamba2 states.
    assert names(events) == ["KeyValueCommit", "MambaCommit"]
    for _, *step in events:
        assert_same_objects(step, (model_state.base_metadata, slot_mappings))
    assert seen == [([path], [2])] * 2

    def assert_left_for_the_proposer():
        assert tree.accepted_path.tolist() == [path]
        assert tree.num_accepted_drafts.tolist() == [2]
        assert tree.node_tokens.dtype == torch.int64
        assert tree.node_tokens.tolist() == [tokens]
        assert tree.logits is logits

    assert_left_for_the_proposer()
    # The path is a copy: the sampler writes the next step into its buffer.
    input_batch.spec_tree_path.zero_()
    assert tree.accepted_path.tolist() == [path]

    # The runner then post-processes the model state. The hook of the base
    # runs with the runner's arguments: the mixin has none of its own, which
    # could commit the step again or take the logits from the proposer.
    args = (input_batch.idx_mapping, num_sampled, torch.zeros(1, dtype=torch.int32))
    model_state.postprocess_state(*args)

    assert ModelState.postprocess_state is BaseState.postprocess_state
    assert names(events) == ["KeyValueCommit", "MambaCommit", "postprocess_state"]
    assert_same_objects(events[2][1:], args)
    assert_left_for_the_proposer()

    # Without a new step a further call commits nothing, and tells the
    # proposer that no tree was verified.
    events.clear()
    model_state.commit_tree_step(num_sampled)
    assert events == []
    assert tree.logits is None


@pytest.mark.parametrize(
    ("step", "parents", "path"),
    [
        # The plain sampler ran and left no path: on a tree step, and on a
        # prompt chunk, which is no tree step.
        pytest.param("decode", TREE, None, id="no_path"),
        pytest.param("prompt_chunk", CHAIN, None, id="prompt_chunk"),
        # The tree sampler also leaves the path of these steps, a path of
        # their rows as a chain.
        pytest.param("padded_prompt_tail", CHAIN, [0], id="padded_prompt_tail"),
        pytest.param("short_step", CHAIN, [0, 1], id="short_step"),
    ],
)
def test_commit_tree_step_commits_a_verified_tree_only(
    prepared, events, step, parents, path
):
    """The runner calls the speculator's `commit_spec_tree`, and so
    `commit_tree_step`, behind the sampler of every step. No path is
    committed, and no logits are left for the proposer, unless the runner's
    tree sampler accepted a path of a tree step."""
    model_state = make_model_state(events)
    tree = model_state.tree
    input_batch = make_step(step, parents)
    run_prepare_attn(model_state, input_batch)
    model_state.compute_sample_logits(torch.randn(input_batch.num_tokens, VOCAB))
    num_sampled = torch.ones(1, dtype=torch.int32)
    if path is not None:
        num_sampled = accept(input_batch, path)

    model_state.commit_tree_step(num_sampled)

    assert events == []
    assert tree.logits is None
    assert model_state._tree_batch is None
    # As a tree state starts.
    assert tree.accepted_path.tolist() == [list(range(NUM_NODES))]
    assert tree.num_accepted_drafts.tolist() == [0]
    assert not tree.node_tokens.any()


def make_sampler(sampling_params, use_fp64_gumbel, prefill_len):
    """The stock `Sampler` of one request whose prompt has `prefill_len`
    tokens."""
    device = torch.device("cuda")
    req_states = RequestState(
        max_num_reqs=1,
        max_model_len=1024,
        max_num_batched_tokens=NUM_NODES,
        num_speculative_steps=NUM_NODES - 1,
        vocab_size=VOCAB,
        device=device,
    )
    req_states.prefill_len.np[:] = prefill_len
    req_states.prefill_len.copy_to_uva()
    sampler = Sampler(
        vllm_config=SimpleNamespace(reasoning_config=None, speculative_config=None),
        max_num_reqs=1,
        vocab_size=VOCAB,
        device=device,
        req_states=req_states,
        num_speculative_tokens=NUM_NODES - 1,
        use_fp64_gumbel=use_fp64_gumbel,
    )
    sampler.add_request(0, sampling_params)
    sampler.apply_staged_writes()
    return sampler


@requires_cuda
@pytest.mark.parametrize(
    ("step", "mismatched", "want_path", "sampling_params", "use_fp64_gumbel"),
    [
        pytest.param(
            "decode",
            (1, 4, 6),
            [0, 2, 3, 5, 7],
            SamplingParams(seed=20),
            False,
            id="temperature_1",
        ),
        pytest.param(
            "decode",
            (1, 4, 6),
            [0, 2, 3, 5, 7],
            SamplingParams(top_p=0.5, seed=20),
            False,
            id="top_p",
        ),
        pytest.param(
            "decode",
            (1, 4, 6),
            [0, 2, 3, 5, 7],
            SamplingParams(top_k=20, seed=20),
            False,
            id="top_k",
        ),
        pytest.param(
            "decode",
            (1, 4, 6),
            [0, 2, 3, 5, 7],
            SamplingParams(temperature=0.7, top_p=0.9, top_k=20, seed=20),
            True,
            id="all_fp64_noise",
        ),
        # A path that ends above the leaves, at a node that is not the row
        # after its parent, and a tree of which no draft is accepted.
        pytest.param(
            "decode", (1, 3, 6), [0, 2, 4], SamplingParams(seed=20), False, id="0_2_4"
        ),
        pytest.param(
            "decode", (1, 2), [0], SamplingParams(seed=20), False, id="no_draft"
        ),
        # Any other step with drafts is verified and accepted as a chain,
        # whatever tree the speculator's table holds.
        pytest.param(
            "short_step",
            (3,),
            [0, 1, 2],
            SamplingParams(temperature=0.7, seed=20),
            False,
            id="short_step",
        ),
        # The drafts of a step that starts within the prompt are placeholders:
        # the token after the prompt is sampled and no draft is accepted.
        pytest.param(
            "padded_prompt_tail",
            (3,),
            [0],
            SamplingParams(seed=20),
            False,
            id="padded_prompt_tail",
        ),
    ],
)
def test_step_emits_the_tokens_of_the_stock_sampler(
    events, step, mismatched, want_path, sampling_params, use_fp64_gumbel
):
    """A step through the hooks of the model state, the tree inputs of the
    runner (`SpecTreeInputs`), its tree sampler (`TreeRejectionSampler`) and
    the commit that the speculator calls from `commit_spec_tree`, in the
    order in which the runner calls them. Lossless: every emitted
    token is the token that `Sampler.sample` samples from the same logits at
    the position of that token, whatever the drafts. A tree step accepts a
    path of the speculator's tree, which is committed and left for the
    proposer; any other step with drafts accepts a path of its rows as a
    chain and commits nothing.

    Token identity for the stock sampler's own seeds and positions implies
    its distribution, which has its own tests."""
    device = torch.device("cuda")
    num_rows, fields = STEPS[step]
    is_tree_step = step == "decode"
    has_prefill = fields.get("has_prefill", False)
    # A decode step right behind the prompt, or the last token of the prompt.
    sampler = make_sampler(
        sampling_params, use_fp64_gumbel, prefill_len=CONTEXT_LEN + has_prefill
    )
    model_state = make_model_state(events, "cuda")
    tree = model_state.tree
    # The parents table of the speculator holds the tree of its last
    # proposal. The model state and the runner are handed the table itself.
    parents = torch.tensor([TREE], dtype=torch.int32, device=device)
    model_state.bind_tree_parents(parents)
    spec_tree = SpecTreeInputs(parents, InputBuffers(1, NUM_NODES, device))
    rejection_sampler = TreeRejectionSampler(sampler, 1, NUM_NODES, device)
    verified = TREE if is_tree_step else CHAIN
    generator = torch.Generator(device).manual_seed(0)
    logits = torch.randn(num_rows, VOCAB, device=device, generator=generator)

    # Plain sampling of every row, at the position that the row's token has
    # on its own root path. The parameters tested here do not read the tokens.
    depth = [len(root_path(verified, node)) - 1 for node in range(num_rows)]
    batch = make_input_batch([0] * num_rows, device)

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

    sample_positions = CONTEXT_LEN + torch.tensor(depth, device=device)
    target_tokens = stock_sampled_tokens(sample_positions)
    # The comparison below can fail: other positions give other tokens.
    assert stock_sampled_tokens(sample_positions + 1) != target_tokens
    # Every draft is the target token of its parent's row, except the nodes
    # of `mismatched`: at most one child of a node holds that token, as in
    # the trees of the tree head.
    tokens = [0] + [target_tokens[verified[node]] for node in range(1, num_rows)]
    for node in mismatched:
        tokens[node] = (tokens[node] + 1) % VOCAB
    input_batch = make_input_batch(tokens, device, **fields)

    model_state.preprocess_state(input_batch, (), SimpleNamespace(), None)
    spec_tree.apply(input_batch, dummy=False)
    slot_mappings = run_prepare_attn(model_state, input_batch)
    assert model_state.compute_sample_logits(logits) is logits
    output = rejection_sampler(logits, input_batch)
    # The speculator's `commit_spec_tree`, then the runner's post-processing.
    model_state.commit_tree_step(output.num_sampled)
    model_state.postprocess_state(input_batch.idx_mapping, output.num_sampled)

    # The runner and the layers verified the same rows the same way.
    assert parents.tolist() == [list(verified)]
    assert input_batch.spec_tree_parents.tolist() == [list(verified)]
    assert input_batch.positions.tolist() == sample_positions.tolist()
    assert tree.active == (num_rows == NUM_NODES)
    assert tree.parent.tolist() == [list(verified)]
    want_sampled = [target_tokens[node] for node in want_path]
    num_sampled = len(want_sampled)
    assert output.sampled_token_ids[0, :num_sampled].tolist() == want_sampled
    assert output.num_sampled.tolist() == [num_sampled]
    assert output.num_rejected.tolist() == [num_rows - num_sampled]
    # The whole row of the sampler's buffer, which the commit and the
    # proposer take: behind the accepted path it is the identity.
    path_row = want_path + list(range(num_sampled, NUM_NODES))
    assert input_batch.spec_tree_path[0].tolist() == path_row
    # Only a tree step is committed and left for the proposer.
    commits = ["KeyValueCommit", "MambaCommit"] if is_tree_step else []
    assert names(events) == ["preprocess_state", *commits, "postprocess_state"]
    if is_tree_step:
        for _, *step_args in events[1:3]:
            assert_same_objects(step_args, (model_state.base_metadata, slot_mappings))
        assert tree.accepted_path[0].tolist() == path_row
        assert tree.num_accepted_drafts.tolist() == [num_sampled - 1]
        assert tree.node_tokens.tolist() == [tokens]
        assert tree.logits is logits
    else:
        assert tree.logits is None


def accept_reference(parent, tokens, target_tokens):
    """The acceptance rule of the runner's tree sampler on the rows of one
    request: `tokens` are the tokens of the rows and `target_tokens` the
    token that the target sampled at each row. From the root, the lowest row
    that is a child of the row accepted last and holds the target token of
    that row is accepted, down to a row without such a child. Returns the
    accepted rows and the tokens that the step emits, which are the target
    tokens of those rows."""
    path = [0]
    while True:
        last = path[-1]
        children = [
            row
            for row in range(1, len(tokens))
            if parent[row] == last and tokens[row] == target_tokens[last]
        ]
        if not children:
            return path, [target_tokens[row] for row in path]
        path.append(children[0])


@requires_cuda
@pytest.mark.parametrize(
    ("num_nodes", "num_rows"),
    [
        # A tree step, a row per node: every tree of 2, 3, 5 and 8 nodes and
        # a sample of the trees of 12 and of 31 nodes. With 3, 5, 12 and 31
        # nodes the kernel has vector lanes that are no nodes.
        *(
            pytest.param(num_nodes, num_nodes, id=f"{num_nodes}_nodes")
            for num_nodes in (*ENUMERATED_NUM_NODES, *SAMPLED_NUM_NODES)
        ),
        # Fewer rows than the tree has nodes, as in a step that the context
        # limit of the model cuts short.
        pytest.param(NUM_NODES, 5, id=f"{NUM_NODES}_nodes-5_rows"),
    ],
)
def test_tree_sampler_accepts_the_path_of_the_reference(num_nodes, num_rows):
    """The acceptance kernel of the runner's tree sampler against
    `accept_reference` on the trees of each size: a request per tree, all in
    one launch, with random node tokens and target tokens of a vocabulary of
    3, so that siblings often hold the same token and the lowest one must be
    taken. For every request the kernel returns the number of accepted rows
    as the number of sampled tokens, emits the target tokens of the accepted
    rows, and leaves the accepted rows in the path, which is the identity
    behind them."""
    device = torch.device("cuda")
    trees = trees_of(num_rows)
    # The few trees of a small size are tested on many draws of the tokens.
    trees = trees * max(1, 256 // len(trees))
    num_reqs = len(trees)
    generator = torch.Generator().manual_seed(num_nodes + num_rows)
    shape = (num_reqs, num_rows)
    tokens = torch.randint(3, shape, generator=generator, dtype=torch.int32)
    target_tokens = torch.randint(3, shape, generator=generator)
    # The parents table has a column per node. The columns behind the rows
    # of a request name the root: a kernel that read them would take rows of
    # the next request for children of the root.
    parents = torch.zeros(num_reqs, num_nodes, dtype=torch.int32, device=device)
    parents[:, :num_rows] = torch.tensor(trees, dtype=torch.int32, device=device)
    path = torch.zeros(num_reqs, num_nodes, dtype=torch.int32, device=device)
    sampled = torch.zeros(num_reqs, num_nodes, dtype=torch.int64, device=device)
    num_sampled = torch.zeros(num_reqs, dtype=torch.int32, device=device)
    num_tokens = num_reqs * num_rows

    # The arguments in the order and with the dtypes of the launch in
    # `TreeRejectionSampler.__call__`.
    _tree_accept_kernel[(num_reqs,)](
        path,
        path.stride(0),
        num_sampled,
        sampled,
        sampled.stride(0),
        target_tokens.flatten().to(device),
        tokens.flatten().to(device),
        # Every root is behind its prompt: position 0, a prompt of 0 tokens.
        torch.zeros(num_tokens, dtype=torch.int64, device=device),
        torch.arange(num_tokens, dtype=torch.int64, device=device),
        num_rows * torch.arange(num_reqs + 1, dtype=torch.int32, device=device),
        parents,
        parents.stride(0),
        torch.arange(num_reqs, dtype=torch.int64, device=device),
        torch.zeros(num_reqs, dtype=torch.int32, device=device),
        TREE_SIZE=num_nodes,
        PADDED_TREE_SIZE=triton.next_power_of_2(num_nodes),
        num_warps=1,
    )

    tokens, target_tokens = tokens.tolist(), target_tokens.tolist()
    results = zip(num_sampled.tolist(), sampled.tolist(), path.tolist())
    for i, (got_num, got_sampled, got_path) in enumerate(results):
        want_path, want_sampled = accept_reference(
            trees[i], tokens[i], target_tokens[i]
        )
        assert got_num == len(want_path)
        assert got_sampled[:got_num] == want_sampled
        # Behind the accepted rows the path is the identity.
        assert got_path == want_path + list(range(len(want_path), num_nodes))
