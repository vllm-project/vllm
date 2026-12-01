# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A TreeFlash verify step on the layers of Nemotron-H, up to the commit.

One Mamba2 layer and one attention layer run behind a `TreeVerifyState`, as a
worker runs them: the add-on stages the tree, the Mamba2 layer verifies its
rows and both layers commit the accepted path. The reference is the stock
chain step of the same layer on a root path.
"""

import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from tests.models.nemotron_h.utils import (
    DEVICE,
    HAS_TREE_KERNELS,
    LATE_CHILD,
    N_NODES,
    SIX_CARRIES,
    SKIP_REASON,
    STAR,
    VerifyStep,
    assert_state_matches,
    assert_within_bf16_rounding,
    random_tree,
    rel_rms,
    root_path,
    speculative_config,
    state_slots,
)

if not HAS_TREE_KERNELS:
    pytest.skip(SKIP_REASON, allow_module_level=True)

from vllm.config import VllmConfig, set_current_vllm_config  # noqa: E402
from vllm.config.compilation import CUDAGraphMode  # noqa: E402
from vllm.config.mamba import MambaBackendEnum, MambaConfig  # noqa: E402
from vllm.distributed import parallel_state  # noqa: E402
from vllm.forward_context import set_forward_context  # noqa: E402
from vllm.model_executor.layers.attention import Attention  # noqa: E402
from vllm.model_executor.layers.mamba.mamba_utils import (  # noqa: E402
    is_conv_state_dim_first,
)
from vllm.model_executor.layers.mamba.ops import ssu_dispatch  # noqa: E402
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry  # noqa: E402
from vllm.models.nemotron_h.nvidia.ops.cute_dsl.tree_attention_window import (  # noqa: E402
    _TREE_ATTENTION_WINDOW_KERNEL,
)
from vllm.models.nemotron_h.nvidia.ops.cute_dsl.tree_causal_conv1d import (  # noqa: E402
    _TREE_CAUSAL_CONV1D_KERNEL,
)
from vllm.models.nemotron_h.nvidia.ops.cute_dsl.tree_ssu import (  # noqa: E402
    _TREE_SSU_KERNEL,
)
from vllm.models.nemotron_h.nvidia.tree_mamba import TreeMambaMixer2  # noqa: E402
from vllm.utils.torch_utils import set_default_torch_dtype  # noqa: E402
from vllm.v1.attention.backends.mamba2_attn import (  # noqa: E402
    Mamba2AttentionMetadata,
)
from vllm.v1.kv_cache_interface import MambaSpec  # noqa: E402
from vllm.v1.worker.gpu.spec_decode.solospec.replay import (  # noqa: E402
    ReplayDraftState,
)
from vllm.v1.worker.gpu.spec_decode.treeflash.tree import (  # noqa: E402
    CONV_HISTORY,
    TreeState,
)
from vllm.v1.worker.gpu.spec_decode.treeflash.verify_state import (  # noqa: E402
    TreeVerifyState,
)
from vllm.v1.worker.replayssm_utils import ReplaySSMModelContext  # noqa: E402

DTYPE = torch.bfloat16
MAMBA, ATTENTION = "mamba", "attention"

# The Mamba2 layer of Nemotron-H.
NUM_HEADS, HEAD_DIM, STATE_SIZE, NUM_GROUPS = 128, 64, 128, 8
INTERMEDIATE = NUM_HEADS * HEAD_DIM
CONV_DIM = INTERMEDIATE + 2 * NUM_GROUPS * STATE_SIZE
# Columns of a conv line: the history that stays, then one per verify row.
FIRST_ROW_COLUMN = CONV_HISTORY - 1
# The state slots of the request, in an order that is not the order of the
# rows. Block 0 is the null block.
SLOTS = [5, 2, 7, 1, 8, 3, 6, 4]
# Tokens that the request accepted in the step before.
NUM_ACCEPTED = 3
# Bounds of the kernel tests (`test_tree_ssu.py`) on the share of elements
# whose bits differ from the stock chain.
OUTPUT_MAX_DIFFERING = 2e-3
STATE_MAX_DIFFERING = 1e-3
# ReplaySSM: FlashInfer's replay window, then a ring row per verify row.
REPLAY_WINDOW = 16


class MambaLayer:
    """A Mamba2 layer of Nemotron-H with its caches."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        mamba: dict | None = None,
        cache: dict | None = None,
        model_dtype: torch.dtype = DTYPE,
        mixer: dict | None = None,
        num_nodes: int = N_NODES,
        method: str | None = None,
    ) -> None:
        flashinfer = MambaConfig(backend=MambaBackendEnum.FLASHINFER)
        self.config = VllmConfig(mamba_config=flashinfer)
        spec = speculative_config(num_nodes)
        spec.method = method
        self.config.speculative_config = spec
        self.num_nodes = num_nodes
        self.slots = SLOTS if num_nodes == N_NODES else state_slots(num_nodes)
        mamba_config = self.config.mamba_config
        # Set after the fact: a configuration checks some of these itself.
        for section, values in (
            (mamba_config, mamba),
            (self.config.cache_config, cache),
        ):
            for name, value in (values or {}).items():
                setattr(section, name, value)
        # What a worker sets up before it builds and runs a model.
        monkeypatch.setattr(
            parallel_state,
            "get_tp_group",
            lambda: SimpleNamespace(world_size=1, rank_in_group=0),
        )
        monkeypatch.setattr(
            ssu_dispatch,
            "_mamba_ssu_backend",
            ssu_dispatch.FlashInferSSUBackend(mamba_config),
        )
        self._generator = torch.Generator(DEVICE).manual_seed(0)
        mixer_args = dict(
            hidden_size=64,
            ssm_state_size=STATE_SIZE,
            conv_kernel_size=CONV_HISTORY + 1,
            intermediate_size=INTERMEDIATE,
            use_conv_bias=True,
            use_bias=False,
            n_groups=NUM_GROUPS,
            num_heads=NUM_HEADS,
            head_dim=HEAD_DIM,
            model_config=SimpleNamespace(dtype=model_dtype),
            cache_config=self.config.cache_config,
            prefix=MAMBA,
        )
        with (
            set_current_vllm_config(self.config),
            set_default_torch_dtype(DTYPE),
            torch.device(DEVICE),
        ):
            self.mixer = layer = TreeMambaMixer2(**(mixer_args | (mixer or {})))
        for weight in (layer.conv_weights, layer.conv1d.bias, layer.D, layer.dt_bias):
            weight.copy_(self.randn(*weight.shape))
        layer.A.copy_(-self.randn(NUM_HEADS).float().abs() - 0.5)

        num_blocks = 1 + num_nodes
        conv_columns = FIRST_ROW_COLUMN + num_nodes
        conv_shape = (
            (num_blocks, CONV_DIM, conv_columns)
            if is_conv_state_dim_first()
            else (num_blocks, conv_columns, CONV_DIM)
        )
        layer.kv_cache = (
            self.randn(*conv_shape),
            self.randn(num_blocks, NUM_HEADS, HEAD_DIM, STATE_SIZE).to(
                layer.get_state_dtype()[1]
            ),
        )
        self.state_indices = torch.tensor(
            [self.slots], dtype=torch.int32, device=DEVICE
        )
        self.num_accepted_tokens = torch.zeros(1, dtype=torch.int32, device=DEVICE)
        self.seq_lens = torch.full((1,), 100, dtype=torch.int32, device=DEVICE)
        self.replayssm_scratch = None
        if layer.use_replayssm:
            self._add_replayssm_caches(monkeypatch, num_blocks)

    def _add_replayssm_caches(
        self, monkeypatch: pytest.MonkeyPatch, num_blocks: int
    ) -> None:
        """The rings and ring trackers of FlashInfer ReplaySSM, and its kernel
        for the stock step. The request holds a live slot and the slot that a
        draft pass writes the committed state to."""
        from flashinfer.mamba.checkpointing_ssu import (
            allocate_checkpointing_ssu_scratch,
            checkpointing_ssu,
        )

        layer = self.mixer
        ring_len = REPLAY_WINDOW + self.num_nodes
        # As in a Mamba cache page: the x, B and dt rings, then the ring
        # trackers (ring_start, num_committed) of each slot.
        layer.kv_cache += (
            self.randn(num_blocks, NUM_HEADS, ring_len, HEAD_DIM),
            self.randn(num_blocks, NUM_GROUPS, ring_len, STATE_SIZE),
            torch.rand(
                num_blocks,
                NUM_HEADS,
                ring_len,
                device=DEVICE,
                generator=self._generator,
            ),
            torch.zeros(num_blocks, 2, dtype=torch.int32, device=DEVICE),
        )
        self.state_indices = self.state_indices[:, :2].contiguous()
        monkeypatch.setattr(
            ssu_dispatch, "_flashinfer_replayssm_kernel", checkpointing_ssu
        )
        self.replayssm_scratch = allocate_checkpointing_ssu_scratch(
            1, NUM_HEADS, self.num_nodes, REPLAY_WINDOW, DTYPE, DEVICE
        )

    def randn(self, *shape: int) -> torch.Tensor:
        return torch.randn(shape, device=DEVICE, generator=self._generator).to(DTYPE)

    def rows(self) -> torch.Tensor:
        """The projected states of the N rows of a step."""
        return self.randn(self.num_nodes, INTERMEDIATE + CONV_DIM + NUM_HEADS)

    def metadata(self, num_rows: int) -> Mamba2AttentionMetadata:
        """The metadata of a decode step of the request with `num_rows` rows."""
        query_start_loc = torch.tensor([0, num_rows], dtype=torch.int32, device=DEVICE)
        return Mamba2AttentionMetadata(
            num_prefills=0,
            num_prefill_tokens=0,
            num_decodes=1,
            num_decode_tokens=num_rows,
            num_reqs=1,
            has_initial_states_p=None,
            query_start_loc_p=None,
            state_indices_tensor_p=None,
            state_indices_tensor_d=self.state_indices,
            query_start_loc_d=query_start_loc,
            num_accepted_tokens=self.num_accepted_tokens,
            seq_lens=self.seq_lens,
            replayssm_scratch=self.replayssm_scratch,
            replayssm_state_indices_d=self.state_indices[:, 0].contiguous(),
        )

    def step(self, rows: torch.Tensor, num_accepted: int) -> torch.Tensor:
        """The output rows of a decode step on the caches of the layer: a tree
        step if the bound tree is active."""
        self.num_accepted_tokens.fill_(num_accepted)
        output = torch.empty(len(rows), INTERMEDIATE, dtype=DTYPE, device=DEVICE)
        with set_forward_context({MAMBA: self.metadata(len(rows))}, self.config):
            self.mixer.conv_ssm_forward(rows, output)
        return output

    def chain_step(
        self, caches: tuple[torch.Tensor, ...], rows: torch.Tensor, num_accepted: int
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        """The output rows of the stock step on `rows` as a chain and the
        caches that it leaves, from a copy of `caches`."""
        layer = self.mixer
        tree_caches, tree = layer.kv_cache, layer.tree
        layer.kv_cache = chain_caches = tuple(cache.clone() for cache in caches)
        # Without a tree the layer is its base class.
        layer.tree = None
        output = self.step(rows, num_accepted)
        layer.kv_cache, layer.tree = tree_caches, tree
        return output, chain_caches


class AttentionLayer(Attention):
    """The attention layer of a `VerifyStep` as the add-on finds it: its tree
    path is in the backend implementation."""

    def __init__(self, step: VerifyStep) -> None:
        nn.Module.__init__(self)
        self.impl = step.impl
        self.kv_cache = step.kv_cache


class Step:
    """A step of the tree `parent` behind `prefix_len` committed tokens, on
    one Mamba2 layer and one attention layer behind a `TreeVerifyState`."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        parent: tuple[int, ...],
        prefix_len: int,
        ssm_cache_dtype: str = "bfloat16",
    ) -> None:
        num_nodes = len(parent)
        self.mamba = MambaLayer(
            monkeypatch,
            cache={"mamba_ssm_cache_dtype": ssm_cache_dtype},
            num_nodes=num_nodes,
        )
        self.attention = VerifyStep(parent, prefix_len)
        model = nn.Module()
        model.mamba = self.mamba.mixer
        model.attention = AttentionLayer(self.attention)
        layers = {MAMBA: model.mamba, ATTENTION: model.attention}
        # The fields of a server configuration that the add-on reads.
        config = SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=1),
            speculative_config=speculative_config(num_nodes),
            compilation_config=SimpleNamespace(
                cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
                static_forward_context=layers,
            ),
        )
        self.state = TreeVerifyState(config, model, DEVICE)
        self.tree = self.attention.tree = self.state.tree
        # Each layer in a cache group of its own.
        groups = [SimpleNamespace(layer_names=[name]) for name in layers]
        self.state.initialize_kv_cache(SimpleNamespace(kv_cache_groups=groups))

        # What a worker does before the forward of a tree step: the drafter's
        # tree is in `parent`, the add-on decides and stages.
        self.tree.parent.copy_(torch.tensor([parent]))
        batch = SimpleNamespace(
            num_reqs=1,
            num_tokens=num_nodes,
            num_scheduled_tokens=np.array([num_nodes]),
            num_draft_tokens=num_nodes - 1,
            has_prefill=False,
            decode_graph_eligible=True,
            seq_lens=self.attention.seq_lens,
        )
        metadata = {
            MAMBA: self.mamba.metadata(num_nodes),
            ATTENTION: self.attention.metadata,
        }
        self.state.record_step(batch, metadata)
        assert self.tree.active


def accept(tree: TreeState, path: list[int]) -> None:
    """What the acceptor writes when the request accepts `path`."""
    tree.path[0, : len(path)] = torch.tensor(path, dtype=torch.int32)
    tree.count[0] = len(path) - 1
    tree.commit_pending = True


def conv_line(caches: tuple[torch.Tensor, ...], line: int) -> torch.Tensor:
    """The conv line of the request as (dim, columns)."""
    conv_state = caches[0] if is_conv_state_dim_first() else caches[0].transpose(1, 2)
    return conv_state[line]


@pytest.mark.parametrize(
    ("parent", "accepted", "prefix_len", "ssm_cache_dtype"),
    [
        # 0-2-4-5-6: every accepted draft is off the spine, and moves across a
        # page boundary of the key/value cache.
        pytest.param(LATE_CHILD, 6, 60, "bfloat16", id="late_child"),
        # One draft accepted, behind a context shorter than the step.
        pytest.param(STAR, 5, 5, "bfloat16", id="star"),
        pytest.param(LATE_CHILD, 6, 60, "float32", id="late_child-fp32"),
        # 12 nodes: 0-1-2-3-4-11 is off the spine from depth 5 on.
        pytest.param(SIX_CARRIES, 11, 60, "float32", id="six_carries-fp32"),
        pytest.param(random_tree(1, 12), 10, 5, "bfloat16", id="random12"),
    ],
)
@torch.inference_mode()
def test_layers_verify_and_commit_a_tree_step(
    monkeypatch: pytest.MonkeyPatch,
    parent: tuple[int, ...],
    accepted: int,
    prefix_len: int,
    ssm_cache_dtype: str,
) -> None:
    step = Step(monkeypatch, parent, prefix_len, ssm_cache_dtype)
    mamba, attention = step.mamba, step.attention
    slots = mamba.slots
    caches = mamba.mixer.kv_cache
    start = tuple(cache.clone() for cache in caches)
    rows = mamba.rows()

    # 1. Mamba2: every node has the output row and the state of the chain step
    # on its root path.
    output = mamba.step(rows, NUM_ACCEPTED)
    state_col = step.tree.state_col[0].tolist()
    for node in range(len(parent)):
        path = root_path(parent, node)
        chain_output, chain_caches = mamba.chain_step(start, rows[path], NUM_ACCEPTED)
        assert_within_bf16_rounding(
            output[node], chain_output[-1], OUTPUT_MAX_DIFFERING
        )
        assert_state_matches(
            caches[1][slots[state_col[node]]],
            chain_caches[1][slots[len(path) - 1]],
            STATE_MAX_DIFFERING,
        )

    # 2. After the commit the caches hold the accepted path where the chain
    # step on it leaves it: the conv line bit for bit, a state as in 1, and
    # the accepted keys and values at the first positions of the step with no
    # other byte changed.
    path = root_path(parent, accepted)
    nodes = attention.read(attention.positions)
    before = attention.kv_cache.clone()
    accept(step.tree, path)
    step.state.commit_step()
    _, chain_caches = mamba.chain_step(start, rows[path], NUM_ACCEPTED)
    columns = slice(0, FIRST_ROW_COLUMN + len(path))
    assert torch.equal(
        conv_line(caches, slots[0])[:, columns],
        conv_line(chain_caches, slots[0])[:, columns],
    )
    for depth in range(len(path)):
        assert_state_matches(
            caches[1][slots[depth]], chain_caches[1][slots[depth]], STATE_MAX_DIFFERING
        )
    committed = attention.kv_cache.clone()
    attention.kv_cache.copy_(before)
    attention.write(attention.positions[: len(path)], nodes[path])
    assert torch.equal(committed, attention.kv_cache)


@pytest.mark.parametrize(
    ("parent", "ssm_cache_dtype"),
    [(LATE_CHILD, "bfloat16"), (SIX_CARRIES, "float32")],
    ids=["8-bf16", "12-fp32"],
)
@torch.inference_mode()
def test_tree_step_compiles_no_kernel_after_warmup(
    monkeypatch: pytest.MonkeyPatch, parent: tuple[int, ...], ssm_cache_dtype: str
) -> None:
    """The keys that the layers register for warm-up are those a step launches."""
    kernels = (
        _TREE_CAUSAL_CONV1D_KERNEL,
        _TREE_SSU_KERNEL,
        _TREE_ATTENTION_WINDOW_KERNEL,
    )
    for kernel in kernels:
        monkeypatch.setattr(kernel, "_compiled_cache", {})
    registry = JitWarmupRegistry(VllmConfig())
    with registry.activate():
        step = Step(monkeypatch, parent, 60, ssm_cache_dtype)
    registry.warmup()

    def fail(compile_key):
        raise AssertionError(f"compiled {compile_key} in a step")

    for kernel in kernels:
        monkeypatch.setattr(kernel, "compile", fail)
    step.mamba.step(step.mamba.rows(), NUM_ACCEPTED)
    step.attention.tree_rows()


def ring_rows(
    caches: tuple[torch.Tensor, ...], slot: int, rows: list[int]
) -> list[torch.Tensor]:
    """The x, dt and B rows of the ring of `slot`."""
    x_ring, b_ring, dt_ring = caches[2:5]
    return [x_ring[slot][:, rows], dt_ring[slot][:, rows], b_ring[slot][:, rows]]


@pytest.mark.parametrize("ssm_cache_dtype", ["bfloat16", "float32"])
@torch.inference_mode()
def test_tree_steps_with_replayssm_match_the_replayssm_chain(
    monkeypatch: pytest.MonkeyPatch, ssm_cache_dtype: str
) -> None:
    """Steps of 12-node trees on a Mamba2 layer with FlashInfer ReplaySSM, as
    a SoloSpec server runs them: the draft pass writes the committed state to
    the second slot, the layer verifies the tree, the add-on commits the
    accepted path and the stock trackers advance. Each step continues the
    caches of the last one and is compared with the stock ReplaySSM step from
    the same caches: the output row of every node with the chain on its root
    path, and after the commit the chain on the accepted path: the conv line,
    the rows of the ring window that the trackers then hold, and the live
    state. The first step is the last prompt token run as a decode, with no
    draft pass before it. The steps cross checkpoints and the end of the
    ring."""
    num_nodes = 12
    mamba = MambaLayer(
        monkeypatch,
        cache={"use_replayssm": True, "mamba_ssm_cache_dtype": ssm_cache_dtype},
        num_nodes=num_nodes,
        method="solospec",
    )
    layer = mamba.mixer
    caches = layer.kv_cache
    live, second = mamba.state_indices[0].tolist()
    ring_len = REPLAY_WINDOW + num_nodes
    trackers = (layer._replayssm_ring_start, layer._replayssm_prev_num_accepted)
    # A committed history that wraps around the end of the ring.
    trackers[0][live], trackers[1][live] = ring_len - 3, 5
    model = nn.Module()
    model.mamba = layer
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=1),
        speculative_config=mamba.config.speculative_config,
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
            static_forward_context={MAMBA: layer},
        ),
    )
    state = TreeVerifyState(config, model, DEVICE)
    cache_config = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(layer_names=[MAMBA])]
    )
    state.initialize_kv_cache(cache_config)
    tree = state.tree
    # SoloSpec's draft pass and the model state's tracker update.
    draft_pass = ReplayDraftState([[layer]], max_num_reqs=1, num_cols=1)
    spec = MambaSpec(
        block_size=256,
        shapes=tuple(cache.shape[1:] for cache in caches),
        dtypes=tuple(cache.dtype for cache in caches),
    )
    ring_trackers = ReplaySSMModelContext.create(
        [([layer], spec, mamba.state_indices.clone())],
        max_num_reqs=1,
        materialize_prefixes=False,
    )

    def ints(values: list[int]) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.int32, device=DEVICE)

    rng = random.Random(0)
    num_accepted = 1
    checkpoints = wraps = 0
    for step in range(8):
        prompt_tail = step == 0
        parent = (
            tuple(range(-1, num_nodes - 1)) if prompt_tail else random_tree(step, 12)
        )
        before = tuple(cache.clone() for cache in caches)
        start, committed = (int(t[live]) for t in trackers)
        checkpoint = committed + num_nodes > REPLAY_WINDOW
        checkpoints += checkpoint
        wraps += start + committed + num_nodes > ring_len
        if prompt_tail:
            # A stale second slot, which the add-on must fill itself.
            caches[1][second].fill_(float("nan"))
        else:
            draft_pass.prepare({MAMBA: mamba.metadata(num_nodes)})
        tree.parent.copy_(torch.tensor([parent]))
        batch = SimpleNamespace(
            num_reqs=1,
            num_tokens=num_nodes,
            num_scheduled_tokens=np.array([num_nodes]),
            num_draft_tokens=num_nodes - 1,
            has_prefill=prompt_tail,
            decode_graph_eligible=True,
            seq_lens=mamba.seq_lens,
        )
        state.record_step(batch, {MAMBA: mamba.metadata(num_nodes)})
        assert tree.active
        rows = mamba.rows()
        output = mamba.step(rows, num_accepted)

        for node in range(num_nodes):
            path = root_path(parent, node)
            chain_output, _ = mamba.chain_step(before, rows[path], num_accepted)
            # FlashInfer's step multiplies bf16 operands (3.2e-3 at most here).
            assert rel_rms(output[node], chain_output[-1]) < 1e-2, (step, node)
        # A stock step of N rows checkpoints as the trackers do; the state it
        # leaves in the live slot is the one before its rows. (Its conv
        # writes its output over its input rows.)
        _, checkpoint_caches = mamba.chain_step(before, rows.clone(), num_accepted)

        # A prompt tail is accepted as the chain: its one token.
        path = [0] if prompt_tail else root_path(parent, rng.randrange(num_nodes))
        if not prompt_tail:
            accept(tree, path)
            state.commit_step()
        _, chain_caches = mamba.chain_step(before, rows[path], num_accepted)
        ring_trackers.postprocess(
            idx_mapping=None,
            query_metadata=ints([num_nodes]),
            query_metadata_is_cumulative=False,
            num_computed_tokens=ints([100 + 20 * step]),
            num_computed_is_post_step=False,
            num_accepted_tokens=ints([len(path)]),
            is_prefilling=torch.tensor([False], device=DEVICE),
            live_cols=None,
            num_reqs=1,
        )
        num_accepted = len(path)

        # The trackers advance as after the chain step, and the window they
        # now hold has the chain's rows: those of earlier steps and the
        # appended rows of the path.
        next_start, next_committed = (int(t[live]) for t in trackers)
        assert (next_start, next_committed) == (
            ((start + committed) % ring_len, len(path))
            if checkpoint
            else (start, committed + len(path))
        )
        window = [(next_start + i) % ring_len for i in range(next_committed)]
        tree_rows = ring_rows(caches, live, window)
        chain_rows = ring_rows(chain_caches, live, window)
        for tree_row, chain_row in zip(tree_rows, chain_rows):
            if tree_row.dtype == torch.float32:
                torch.testing.assert_close(tree_row, chain_row, rtol=1e-5, atol=1e-6)
            else:
                assert_within_bf16_rounding(tree_row, chain_row, OUTPUT_MAX_DIFFERING)
        columns = slice(0, FIRST_ROW_COLUMN + len(path))
        assert torch.equal(
            conv_line(caches, live)[:, columns],
            conv_line(chain_caches, live)[:, columns],
        )
        # A checkpoint leaves the committed state in the live slot, as the
        # stock kernel's replay does (bit for bit on these inputs); otherwise
        # the slot keeps the checkpoint.
        if checkpoint:
            assert rel_rms(caches[1][live], checkpoint_caches[1][live]) < 1e-3, step
        else:
            assert torch.equal(caches[1][live], before[1][live])
    assert checkpoints and checkpoints < 8 and wraps


# id: (phrase of the requirement, arguments of `MambaLayer`).
UNSUPPORTED = {
    "backend": (
        "--mamba-backend flashinfer",
        {"mamba": {"backend": MambaBackendEnum.TRITON}},
    ),
    "ssu-algorithm": (
        "the default Mamba SSU algorithm",
        {"mamba": {"ssu_algorithm": "simple"}},
    ),
    "model-dtype": ("a bfloat16 model", {"model_dtype": torch.float32}),
    "conv-state-dtype": (
        "a bfloat16 Mamba conv state",
        {"cache": {"mamba_cache_dtype": "float32"}},
    ),
    "ssm-state-dtype": (
        "a bfloat16 or float32 Mamba SSM state",
        {"cache": {"mamba_ssm_cache_dtype": "float16"}},
    ),
    "stochastic-rounding": (
        "no Mamba cache stochastic rounding",
        {"mamba": {"enable_stochastic_rounding": True}},
    ),
    "replayssm": (
        "ReplaySSM only with method='solospec'",
        {"cache": {"use_replayssm": True}},
    ),
    "taps": ("a Mamba conv kernel of 4 taps", {"mixer": {"conv_kernel_size": 3}}),
    "conv-bias": ("a Mamba conv bias", {"mixer": {"use_conv_bias": False}}),
    "activation": ("the SiLU conv activation", {"mixer": {"activation": "gelu"}}),
}


@pytest.mark.parametrize(
    ("phrase", "setup"), list(UNSUPPORTED.values()), ids=list(UNSUPPORTED)
)
def test_mamba_layer_refuses_an_unsupported_setup(
    monkeypatch: pytest.MonkeyPatch, phrase: str, setup: dict
) -> None:
    """Every requirement of the layer is refused by name when it is built."""
    with pytest.raises(ValueError, match=f"^tree_head requires .*{phrase}"):
        MambaLayer(monkeypatch, **setup)
