# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TreeFlash sample-and-match acceptance and server wiring. Results are node
indices, token ids and call orders, so they are compared exactly. The tree
kernels of the target are tested with the model (`tests/models/nemotron_h`)."""

import itertools
import subprocess
import sys
from operator import attrgetter
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from tests.models.nemotron_h.utils import (
    CHAIN,
    N_NODES,
    SIX_CARRIES,
    random_tree,
    requires_cuda,
    requires_tree_kernels,
    root_path,
    stage,
    staged_tree,
)
from vllm.config import CompilationConfig, VllmConfig, set_current_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import parallel_state
from vllm.model_executor.layers.attention import Attention
from vllm.models.nemotron_h.common import model as nemotron_h
from vllm.models.nemotron_h.common.model_state import NemotronHModelState
from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.spec_decode import init_speculator
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.lilicorr import speculator as lilicorr
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler
from vllm.v1.worker.gpu.spec_decode.treeflash import speculator as treeflash
from vllm.v1.worker.gpu.spec_decode.treeflash.acceptor import TreeAcceptor, walk_tree
from vllm.v1.worker.gpu.spec_decode.treeflash.commit import (
    KeyValueCommit,
    MambaCommit,
)
from vllm.v1.worker.gpu.spec_decode.treeflash.tree import TreeState, chain_structure
from vllm.v1.worker.gpu.spec_decode.treeflash.verify_state import TreeVerifyState
from vllm.v1.worker.gpu.states import RequestState

TREEFLASH = "vllm.v1.worker.gpu.spec_decode.treeflash"
NVIDIA = "vllm.models.nemotron_h.nvidia"
VOCAB = 64
# Its deepest root path, 0-2-3-5-7, is not a prefix of the node order.
TREE = (-1, 0, 0, 2, 2, 3, 3, 5)
# Every tree of 8 nodes in node order, parent[i] < i: 7! = 5040 trees.
ALL_TREES = [
    (-1, *parents)
    for parents in itertools.product(*(range(i) for i in range(1, N_NODES)))
]
# 4096 trees of 12 nodes (11 drafts).
TREES_12 = [random_tree(seed, 12) for seed in range(4096)]
CHAIN_12 = tuple(range(-1, 11))


def walk_reference(parent, tokens, draws):
    """Accepted root path and emitted tokens of the rows `tokens`."""
    accepted = [0]
    for node in range(1, len(tokens)):
        if parent[node] in accepted and tokens[node] == draws[parent[node]]:
            accepted.append(node)
    # The deepest accepted node, the lowest index among equals.
    path = max((root_path(parent, node) for node in accepted), key=len)
    return path, [tokens[node] for node in path[1:]] + [draws[path[-1]]]


def make_acceptor(sampling_params=None, use_fp64_gumbel=False):
    """A `TreeAcceptor` over the stock `Sampler` of one request."""
    device = torch.device("cuda")
    req_states = RequestState(
        max_num_reqs=1,
        max_model_len=1024,
        max_num_batched_tokens=N_NODES,
        num_speculative_steps=N_NODES - 1,
        vocab_size=VOCAB,
        device=device,
    )
    sampler = Sampler(
        vllm_config=SimpleNamespace(reasoning_config=None),
        max_num_reqs=1,
        vocab_size=VOCAB,
        device=device,
        req_states=req_states,
        num_speculative_tokens=N_NODES - 1,
        use_fp64_gumbel=use_fp64_gumbel,
    )
    sampler.add_request(0, sampling_params or SamplingParams())
    sampler.apply_staged_writes()
    tree = TreeState(1, device, N_NODES)
    return TreeAcceptor(sampler, make_speculative_config(), device, tree), tree


def make_speculative_config(tree_head="head.pt", num_nodes=N_NODES):
    return SimpleNamespace(
        tree_head=tree_head,
        num_speculative_tokens=num_nodes - 1,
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
    """A Mamba2 mixer as `TreeVerifyState` sees it: a tree layer with a
    conv-state and an SSM-state cache, without ReplaySSM."""

    def __init__(self, events):
        super().__init__()
        self.events = events
        self.kv_cache = (torch.zeros(1), torch.zeros(1))
        self.use_replayssm = False

    def bind_tree(self, tree):
        self.events.append(("bind_tree",))


class StandInAttention(Attention):
    """An attention layer whose backend implementation is a tree layer, or a
    stock one."""

    def __init__(self, events, is_tree_layer=True):
        nn.Module.__init__(self)
        self.kv_cache = torch.zeros(1)
        impl = SimpleNamespace()
        if is_tree_layer:
            impl.bind_tree = lambda tree: events.append(("bind_tree",))
        self.impl = impl


LAYERS = ("mixer", "attn")


def make_server(events=None, num_nodes=N_NODES):
    """Server configuration and target model of one Mamba2 and one attention
    layer, named `LAYERS`, as the fields that the model state and its add-on
    read. `events` takes the `bind_tree` calls of the two layers."""
    events = [] if events is None else events
    model = nn.Module()
    model.mixer = StandInMixer(events)
    model.attn = StandInAttention(events)
    vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=1),
        speculative_config=make_speculative_config(num_nodes=num_nodes),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
            static_forward_context={"mixer": model.mixer, "attn": model.attn},
        ),
    )
    return vllm_config, model


@requires_cuda
@pytest.mark.parametrize(
    ("num_nodes", "num_rows"), [(N_NODES, N_NODES), (N_NODES, 5), (12, 12), (12, 7)]
)
def test_walk_matches_reference(num_nodes, num_rows):
    """Fewer rows than nodes: a short step, verified and walked as a chain."""
    device = torch.device("cuda")
    if num_rows == num_nodes:
        trees = ALL_TREES if num_nodes == N_NODES else TREES_12
        # The structure as the stage kernel derives it, which
        # `test_treeflash_tree.py` checks on every tree.
        structure = staged_tree(trees).structure
    else:
        trees = [CHAIN if num_nodes == N_NODES else CHAIN_12] * 256
        structure = chain_structure(len(trees), num_nodes, device)
    vocab = 3  # small, so that many drafts match
    generator = torch.Generator().manual_seed(num_rows)
    shape = (len(trees), num_rows)
    tokens = torch.randint(vocab, shape, generator=generator, dtype=torch.int32)
    draws = torch.randint(vocab, shape, generator=generator)
    path = torch.zeros(len(trees), num_nodes, dtype=torch.int32, device=device)
    count = torch.zeros(len(trees), dtype=torch.int32, device=device)
    node_tokens = torch.zeros(len(trees), num_nodes, dtype=torch.int64, device=device)

    sampled, num_sampled = walk_tree(
        draws.flatten().to(device),
        tokens.flatten().to(device),
        num_rows * torch.arange(len(trees) + 1, dtype=torch.int32, device=device),
        structure,
        path,
        count,
        node_tokens,
    )

    tokens, draws = tokens.tolist(), draws.tolist()
    assert node_tokens[:, :num_rows].tolist() == tokens
    results = zip(sampled.tolist(), num_sampled.tolist(), path.tolist(), count.tolist())
    for i, (got_sampled, got_num, got_path, got_count) in enumerate(results):
        want_path, want_sampled = walk_reference(trees[i], tokens[i], draws[i])
        assert got_num == len(want_sampled)
        assert got_count == len(want_path) - 1
        assert got_sampled[:got_num] == want_sampled
        assert got_path[:got_num] == want_path


@requires_cuda
@pytest.mark.parametrize(
    ("num_rows", "sampling_params", "use_fp64_gumbel"),
    [
        pytest.param(N_NODES, SamplingParams(seed=20), False, id="temperature_1"),
        pytest.param(N_NODES, SamplingParams(top_p=0.5, seed=20), False, id="top_p"),
        pytest.param(N_NODES, SamplingParams(top_k=20, seed=20), False, id="top_k"),
        pytest.param(
            N_NODES,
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
    """Lossless: every emitted token is the token that `Sampler.sample` draws
    from the same logits at the position of that token, whatever the drafts.
    A tree step walks the staged tree, a short step its rows as a chain.

    Token identity for the stock sampler's own seeds and positions implies
    its distribution, which has its own tests."""
    device = torch.device("cuda")
    acceptor, tree = make_acceptor(sampling_params, use_fp64_gumbel)
    sampler = acceptor.sampler
    is_tree_step = num_rows == N_NODES
    verified = TREE if is_tree_step else CHAIN
    context_len = 500
    torch.manual_seed(0)
    logits = torch.randn(num_rows, VOCAB, device=device)

    # Plain sampling of every row, at the position that the row's token has
    # on its own root path. The parameters tested here do not read the tokens.
    # The depths are not read from the staged tree, which the acceptor reads.
    depth = [len(root_path(verified, node)) - 1 for node in range(num_rows)]
    batch = make_input_batch([0] * num_rows, context_len, device)

    def stock_draws(pos):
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

    key_pos = context_len + torch.tensor(depth, device=device)
    draws = stock_draws(key_pos)
    # The comparison below can fail: other positions give other tokens.
    assert stock_draws(key_pos + 1) != draws
    # Every draft is the draw of its parent's row, except node 4.
    tokens = [0] + [draws[verified[node]] for node in range(1, num_rows)]
    if is_tree_step:
        tokens[4] = (tokens[4] + 1) % VOCAB
    input_batch = make_input_batch(tokens, context_len, device)
    # The drafter's tree as staged, which a short step must not read.
    stage(tree, [TREE])
    tree.active = is_tree_step
    accepts = []
    tree.on_accept = lambda *args: accepts.append(args)

    output = acceptor(logits, input_batch)

    want_path, _ = walk_reference(verified, tokens, draws)
    want_sampled = [draws[node] for node in want_path]
    num_sampled = len(want_sampled)
    assert output.sampled_token_ids[0, :num_sampled].tolist() == want_sampled
    assert output.num_sampled.tolist() == [num_sampled]
    assert output.num_rejected.tolist() == [num_rows - num_sampled]
    assert tree.path[0, :num_sampled].tolist() == want_path
    assert tree.count.tolist() == [num_sampled - 1]
    # Only a tree step is committed and reported to the speculator.
    assert tree.commit_pending == is_tree_step
    assert len(accepts) == is_tree_step
    if is_tree_step:
        accepted_logits, node_tokens, accepted_sampled = accepts[0]
        assert accepted_logits is logits
        assert node_tokens.tolist() == [tokens]
        assert accepted_sampled is output.sampled_token_ids


@requires_cuda
def test_rejection_sampler_serves_a_padded_prompt_tail(monkeypatch):
    """Placeholder drafts behind the last prompt token go to
    `RejectionSampler`. The step is staged as the chain: nothing to commit."""
    acceptor, tree = make_acceptor()
    monkeypatch.setattr(RejectionSampler, "__call__", lambda *args: "RejectionSampler")
    padded_prompt_tail = make_input_batch(
        [0] * N_NODES, 500, torch.device("cuda"), has_prefill=True
    )
    tree.active = True

    assert acceptor(None, padded_prompt_tail) == "RejectionSampler"
    assert not tree.commit_pending


@pytest.mark.parametrize(
    ("drafted", "num_rows", "batch", "layers_with_metadata", "staged"),
    [
        # The batches the runner sends to the uniform 8-row decode graph.
        pytest.param(TREE, N_NODES, {}, LAYERS, TREE, id="decode"),
        # With 11 drafts: the 12-row decode graph, and 8 rows are no tree step.
        pytest.param(SIX_CARRIES, 12, {}, LAYERS, SIX_CARRIES, id="decode-12"),
        pytest.param(SIX_CARRIES, N_NODES, {}, LAYERS, None, id="8-rows-of-12"),
        # The tree kernels also verify these two: they must not run in the
        # tree that the step before left behind.
        pytest.param(
            TREE, N_NODES, {"has_prefill": True}, LAYERS, CHAIN, id="padded_prompt_tail"
        ),
        # Graph capture and other dummy batches.
        pytest.param(
            TREE, N_NODES, {"num_draft_tokens": 0}, LAYERS, CHAIN, id="no_drafts"
        ),
        # An 8-token prompt chunk has the shape of a decode step, and the
        # attention metadata builder counts it as one.
        pytest.param(
            TREE,
            N_NODES,
            {"has_prefill": True, "decode_graph_eligible": False},
            LAYERS,
            None,
            id="prompt_chunk",
        ),
        pytest.param(TREE, 5, {}, LAYERS, None, id="short_step"),
        # Memory profiling builds no metadata for the Mamba layers.
        pytest.param(TREE, N_NODES, {}, ("attn",), None, id="memory_profiling"),
    ],
)
def test_tree_step_is_the_uniform_decode_of_one_request(
    monkeypatch, drafted, num_rows, batch, layers_with_metadata, staged
):
    """`active` is the one flag the tree layers and the acceptor read. A
    replay of the decode graph runs the tree kernels whatever the flag says,
    so it is set with the runner's rule for that graph, and a tree step
    without a draft tree is staged as the chain. `drafted` is the drafter's
    tree, which sizes the server; `staged` is the tree handed to the stage
    kernel, None on a step that is no tree step."""
    vllm_config, model = make_server(num_nodes=len(drafted))
    tree_verify = TreeVerifyState(vllm_config, model, torch.device("cpu"))
    tree = tree_verify.tree
    tree.parent.copy_(torch.tensor([drafted]))
    tree.commit_pending = True
    stages = []  # per call of the stage kernel: the tree and the argument
    monkeypatch.setattr(
        TreeState,
        "stage",
        lambda self, seq_lens: stages.append((self.parent.tolist(), seq_lens)),
    )
    input_batch = make_input_batch([0] * num_rows, 500, torch.device("cpu"), **batch)

    tree_verify.record_step(input_batch, dict.fromkeys(layers_with_metadata))

    assert tree.active == (staged is not None)
    # A commit that an earlier step left pending is never carried over.
    assert not tree.commit_pending
    assert stages == ([([list(staged)], input_batch.seq_lens)] if staged else [])


@pytest.mark.parametrize(
    ("speculative_config", "has_add_on"),
    [
        pytest.param(None, False, id="no_speculation"),
        pytest.param(make_speculative_config(None), False, id="no_tree_head"),
        pytest.param(make_speculative_config(), True, id="tree_head"),
    ],
)
def test_model_state_runs_the_add_on_around_the_parent_hooks(
    monkeypatch, speculative_config, has_add_on
):
    """Every hook hands the parent the arguments it was called with, except
    `custom_sampler` with `tree_head`, which the add-on answers. With
    `tree_head` the add-on binds after the parent, records the step after the
    parent built its metadata and commits the accepted path before the
    parent's post-processing, which reads the state slot of the accepted
    position. Without it there is no add-on, every hook is one call of the
    parent and none imports TreeFlash code."""
    if not has_add_on:
        # An import of a module that `sys.modules` maps to None raises.
        loaded = [name for name in sys.modules if name.startswith(f"{TREEFLASH}.")]
        for name in (TREEFLASH, *loaded):
            monkeypatch.setitem(sys.modules, name, None)
    # Calls in order. The stage kernel and the commit kernels have their own
    # tests; what is tested here is when they are called and with what.
    events = []

    def record(name, result=None, with_args=True):
        def hook(self, *args):
            events.append((name, *args) if with_args else (name,))
            return result

        return hook

    attn_metadata = dict.fromkeys(LAYERS)
    hooks = "__init__ custom_sampler initialize_kv_cache prepare_attn postprocess_state"
    for name in hooks.split():
        result = attn_metadata if name == "prepare_attn" else None
        hook = record(f"parent.{name}", result)
        monkeypatch.setattr(MambaHybridModelState, name, hook)
    monkeypatch.setattr(TreeState, "stage", record("stage"))
    for commit_cls in (KeyValueCommit, MambaCommit):
        name = commit_cls.__name__
        bind = record(f"{name}.bind_kv_caches", with_args=False)
        monkeypatch.setattr(commit_cls, "bind_kv_caches", bind)
        monkeypatch.setattr(commit_cls, "commit", record(f"{name}.commit"))
    vllm_config, model = make_server(events)
    vllm_config.speculative_config = speculative_config
    device = torch.device("cpu")
    sampler = SimpleNamespace()
    input_batch = make_input_batch([0] * N_NODES, 500, device)
    # The parent's calls, as its hook name and the arguments that the hook of
    # the model state is called with: no default value among them.
    init = ("parent.__init__", vllm_config, model, "encoder_cache", device)
    initialize = ("parent.initialize_kv_cache", "kv_cache_config", "block_tables")
    prepare: tuple = ("parent.prepare_attn", input_batch, "mode", ("tables",), "slots")
    prepare += (["groups"], "config", True, 1, "model_specific")
    postprocess = ("parent.postprocess_state", "idx_mapping", "num_sampled", "computed")

    state = NemotronHModelState(*init[1:])
    custom = state.custom_sampler(sampler)
    state.initialize_kv_cache(*initialize[1:])
    assert state.prepare_attn(*prepare[1:]) is attn_metadata
    if has_add_on:
        # As the acceptor leaves it after a tree step.
        assert state.tree_verify is not None
        state.tree_verify.tree.commit_pending = True
    state.postprocess_state(*postprocess[1:])
    # A step whose tree the acceptor did not walk commits nothing.
    state.postprocess_state(*postprocess[1:])

    if not has_add_on:
        assert state.tree_verify is None
        custom_sampler = ("parent.custom_sampler", sampler)
        calls = [init, custom_sampler, initialize, prepare, postprocess, postprocess]
        assert events == calls
        return
    assert state.tree_verify is not None and custom is not None
    tree = state.tree_verify.tree
    kept_sampler, acceptor = custom
    assert kept_sampler is sampler
    assert isinstance(acceptor, TreeAcceptor) and acceptor.tree is tree
    assert not tree.commit_pending
    assert events == [
        init,
        ("bind_tree",),
        ("bind_tree",),
        initialize,
        ("KeyValueCommit.bind_kv_caches",),
        ("MambaCommit.bind_kv_caches",),
        prepare,
        ("stage", input_batch.seq_lens),
        ("KeyValueCommit.commit", attn_metadata),
        ("MambaCommit.commit", attn_metadata),
        postprocess,
        postprocess,
    ]


@pytest.mark.parametrize(
    "cudagraph_mode",
    [
        CUDAGraphMode.NONE,
        # Mixed FULL graphs would replay the tree kernels on prefill chunks.
        CUDAGraphMode.FULL,
    ],
    ids=attrgetter("name"),
)
def test_add_on_requires_full_graphs_for_decode_steps_only(cudagraph_mode):
    vllm_config, model = make_server()
    vllm_config.compilation_config.cudagraph_mode = cudagraph_mode
    tree_verify = TreeVerifyState(vllm_config, model, torch.device("cpu"))

    with pytest.raises(ValueError, match="tree_head requires cudagraph_mode FULL_AND"):
        tree_verify.initialize_kv_cache("kv_cache_config")


def test_add_on_requires_every_layer_with_a_cache_to_be_a_tree_layer():
    """A stock layer would verify the rows of a tree step as a chain."""
    vllm_config, model = make_server()
    model.stock = StandInAttention([], is_tree_layer=False)

    with pytest.raises(ValueError, match="tree_head requires a target model"):
        TreeVerifyState(vllm_config, model, torch.device("cpu"))


def test_modules_of_a_server_without_tree_head_import_no_treeflash_code():
    """In a fresh process: the model, its model state, the multimodal wrapper
    and the speculator dispatch load nothing of the two TreeFlash packages."""
    script = f"""
import sys
import vllm.model_executor.models.nano_nemotron_vl
import vllm.models.nemotron_h.common.model
import vllm.models.nemotron_h.common.model_state
import vllm.v1.worker.gpu.spec_decode
print([name for name in sys.modules if name.startswith(({NVIDIA!r}, {TREEFLASH!r}))])
"""
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[-1] == "[]"


@requires_tree_kernels
@pytest.mark.parametrize("tree_head", [None, "head.pt"])
def test_tree_layers_are_built_only_with_tree_head(monkeypatch, tree_head):
    """With `tree_head` the Mamba layer and the attention layer of the model
    are built from the tree classes of the `nvidia` folder, without it from
    the stock ones."""
    from vllm.models.nemotron_h.nvidia import tree_attention, tree_mamba

    vllm_config = VllmConfig()
    vllm_config.speculative_config = make_speculative_config(tree_head)
    tp_group = SimpleNamespace(world_size=1, rank_in_group=0)
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: tp_group)
    # The class a constructor picks is recorded, not built.
    monkeypatch.setattr(nemotron_h, "MambaMixer2", lambda **kwargs: "stock")
    monkeypatch.setattr(tree_mamba, "TreeMambaMixer2", lambda **kwargs: "tree")
    monkeypatch.setattr(
        nemotron_h, "Attention", lambda *args, attn_backend, **kwargs: attn_backend
    )
    # Every field of the model config that the two constructors read.
    fields = (
        "hidden_size num_attention_heads num_key_value_heads head_dim ssm_state_size "
        "conv_kernel mamba_num_heads mamba_head_dim use_conv_bias use_bias n_groups "
        "layer_norm_epsilon mamba_hidden_act"
    )
    config = SimpleNamespace(**dict.fromkeys(fields.split(), 4))

    with set_current_vllm_config(vllm_config):
        mixer = nemotron_h.NemotronHMambaDecoderLayer(config, layer_idx=0).mixer
        attn_backend = nemotron_h.NemotronHAttention(config, layer_idx=0).attn

    assert mixer == ("tree" if tree_head else "stock")
    tree_backend = tree_attention.TreeVerifyFlashInferBackend
    assert attn_backend is (tree_backend if tree_head else None)


def test_served_model_classes_name_the_model_state():
    """The runner asks the served class for its model state: the language
    model, or the multimodal wrapper around it."""
    from vllm.model_executor.models.nano_nemotron_vl import NemotronH_Nano_VL_V2

    for model_cls in (nemotron_h.NemotronHForCausalLM, NemotronH_Nano_VL_V2):
        assert model_cls.get_model_state_cls() is NemotronHModelState


@pytest.mark.parametrize("tree_head", [None, "head.pt"])
def test_init_speculator_dispatches_on_tree_head(monkeypatch, tree_head):
    # `init_speculator` resolves the class by its qualified name, so the
    # stand-ins replace the module attributes and keep the base classes.
    class TreeFlash(treeflash.TreeFlashSpeculator):
        def __init__(self, vllm_config, device, req_states):
            self.args = ("TreeFlash", vllm_config, device, req_states)

    class LiLiCorr(lilicorr.LiLiCorrSpeculator):
        def __init__(self, *args):
            self.args = ("LiLiCorr", *args)

    monkeypatch.setattr(treeflash, "TreeFlashSpeculator", TreeFlash)
    monkeypatch.setattr(lilicorr, "LiLiCorrSpeculator", LiLiCorr)
    speculative_config = make_speculative_config(tree_head)
    speculative_config.method = "dflash"
    # The speculator class that the LiLiCorr draft model declares.
    speculative_config.speculator_config = SimpleNamespace(
        speculator_class=f"{lilicorr.__name__}.LiLiCorrSpeculator"
    )
    vllm_config = SimpleNamespace(speculative_config=speculative_config)
    device = torch.device("cpu")

    speculator = init_speculator(vllm_config, device, "req_states")

    if tree_head:
        assert speculator.args == ("TreeFlash", vllm_config, device, "req_states")
    else:
        assert speculator.args == ("LiLiCorr", vllm_config, device)


@pytest.fixture
def server_config(monkeypatch):
    """The supported server, as the fields that `check_requirements` reads."""
    monkeypatch.setattr(treeflash, "entry_points", lambda group: ())
    # The real class, for its `splitting_ops_contain_attention`, without its
    # constructor: `VllmConfig` resolves the field set here. By default a
    # server splits its compiled graph at the attention ops.
    compilation_config = object.__new__(CompilationConfig)
    compilation_config.splitting_ops = list(CompilationConfig._attention_ops)
    return SimpleNamespace(
        model_config=SimpleNamespace(
            logits_processors=None, return_sampling_mask=False
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=1),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
        ),
        compilation_config=compilation_config,
        aux_output_config=SimpleNamespace(enabled=False),
        kv_transfer_config=None,
    )


@pytest.mark.parametrize(
    ("field", "value", "unmet"),
    [
        ("scheduler_config.max_num_seqs", 2, "--max-num-seqs 1"),
        (
            "compilation_config.splitting_ops",
            ["vllm::unified_kv_cache_update"],
            "splitting_ops",
        ),
        ("model_config.logits_processors", ["processors.Custom"], "logits processors"),
        ("model_config.return_sampling_mask", True, "sampling-mask"),
        ("aux_output_config.enabled", True, "routed-expert"),
        (
            "kv_transfer_config",
            SimpleNamespace(kv_connector="ExampleConnector"),
            "KV connector",
        ),
        ("parallel_config.decode_context_parallel_size", 2, "parallel sizes"),
    ],
)
def test_check_requirements_refuses_an_unsupported_server(
    server_config, field, value, unmet
):
    """The error names the unmet requirement and no other."""
    section, _, name = field.rpartition(".")
    owner = attrgetter(section)(server_config) if section else server_config
    setattr(owner, name, value)

    with pytest.raises(ValueError, match=f"tree_head requires .*{unmet}") as exc_info:
        treeflash.check_requirements(server_config)
    assert "; " not in str(exc_info.value)


def test_check_requirements_refuses_an_installed_logits_processor(
    monkeypatch, server_config
):
    """A plugin is loaded whatever `--logits-processors` says."""
    monkeypatch.setattr(treeflash, "entry_points", lambda group: ("plugin",))

    with pytest.raises(ValueError, match="no custom logits processors"):
        treeflash.check_requirements(server_config)


@pytest.fixture
def speculator(monkeypatch, server_config):
    """A `TreeFlashSpeculator` without a drafter: the LiLiCorr base, whose
    constructor reads the drafter's config, is not constructed."""

    def init_base(self, vllm_config, device):
        self.device = device
        self.num_speculative_steps = N_NODES - 1

    monkeypatch.setattr(lilicorr.LiLiCorrSpeculator, "__init__", init_base)
    req_states = SimpleNamespace()
    return treeflash.TreeFlashSpeculator(server_config, torch.device("cpu"), req_states)


def test_speculator_takes_the_tree_of_the_model_state(monkeypatch, speculator):
    """The speculator writes the tree it proposes into the `TreeState` that
    the target's model state owns. A model state without the add-on (a model
    wrapper that does not name `NemotronHModelState`) is refused."""
    monkeypatch.setattr(DFlashSpeculator, "set_attn", lambda *args: None)
    tree = TreeState(1, torch.device("cpu"), N_NODES)

    with pytest.raises(ValueError, match="tree_head requires a target model"):
        speculator.set_attn(SimpleNamespace(), None, None, None, [], [])

    model_state = SimpleNamespace(tree_verify=SimpleNamespace(tree=tree))
    speculator.set_attn(model_state, None, None, None, [], [])
    assert speculator.tree is tree
    assert tree.on_accept == speculator.on_accept
    # The tree builder's output row is the tree's.
    speculator._parent.fill_(3)
    assert tree.parent.tolist() == [[3] * N_NODES]


def test_accepted_path_rows_are_gathered_once(speculator):
    """`on_accept` hands the verified tree to the head and keeps the accepted
    path; the next draft's context then reads that path as a row prefix."""
    hidden_states = torch.arange(10.0)[:, None]
    speculator.hidden_states = hidden_states.clone()
    speculator.tree = tree = TreeState(1, torch.device("cpu"), N_NODES)
    tree.path.copy_(torch.tensor([[0, 2, 5, 3, 4, 5, 6, 7]]))
    tree.count.fill_(2)
    updates = []
    speculator.head = SimpleNamespace(update=lambda *args: updates.append(args))

    speculator.on_accept("logits", "node_tokens", "sampled")
    (update,) = updates
    assert (update[0], update[1], update[4]) == ("logits", "node_tokens", "sampled")
    assert torch.equal(update[2], tree.path[0]) and update[3] is tree.count
    speculator.prepare_context_anchor(1, torch.empty(0), None)
    assert speculator.hidden_states[:3, 0].tolist() == [0.0, 2.0, 5.0]
    torch.testing.assert_close(
        speculator.hidden_states[N_NODES:], hidden_states[N_NODES:]
    )
    # A step that verified no tree moves nothing.
    after = speculator.hidden_states.clone()
    speculator.prepare_context_anchor(1, torch.empty(0), None)
    torch.testing.assert_close(speculator.hidden_states, after)


@pytest.mark.parametrize(
    ("computed", "scheduled", "is_prefilling", "dummy_run", "starts"),
    [
        pytest.param(0, 4, True, False, False, id="prompt_chunk"),
        pytest.param(4, 2, True, False, True, id="final_prompt_chunk"),
        pytest.param(4, 2, True, True, False, id="dummy_run"),
        pytest.param(6, 8, False, False, False, id="decode"),
    ],
)
def test_markov_tables_restart_with_the_final_prompt_chunk(
    monkeypatch, speculator, computed, scheduled, is_prefilling, dummy_run, starts
):
    """A request starts decoding with the draft of its final prompt chunk:
    right before it the head gets the prompt and the first sampled token."""
    monkeypatch.setattr(DFlashSpeculator, "propose", lambda *args, **kwargs: "drafts")
    prompt = [5, 6, 7, 8, 9, 10]
    # The request is in the second slot of the request states.
    all_token_ids = torch.tensor([[0] * 8, prompt + [0, 0]], dtype=torch.int32)
    speculator.req_states.all_token_ids = SimpleNamespace(gpu=all_token_ids)
    speculator.req_states.last_sampled_tokens = torch.tensor([[0], [11]])
    started = []
    speculator.head = SimpleNamespace(
        start_request=lambda tokens: started.append(tokens.tolist())
    )
    input_batch = SimpleNamespace(
        idx_mapping_np=np.array([1]),
        is_prefilling_np=np.array([is_prefilling]),
        prefill_len_np=np.array([len(prompt)]),
        num_computed_prefill_tokens_np=np.array([computed]),
        num_scheduled_tokens=np.array([scheduled]),
    )

    drafts = speculator.propose(input_batch, *[None] * 10, dummy_run=dummy_run)

    assert drafts == "drafts"
    assert started == ([prompt + [11]] if starts else [])
