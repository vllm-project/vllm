# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A LiteTree verify step on the layers of Nemotron-H, up to the commit.

One Mamba2 layer and one attention layer run behind the model state of
Nemotron-H, as a worker runs them: the model state prepares the step, the
Mamba2 layer verifies its rows and both layers commit the accepted path. The
reference is the stock chain step of the same layer on a root path. Also here:
the backends with which the two layers answer the runner's check of a
speculator that drafts trees.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from tests.models.nemotron_h.utils import (
    CONV_HISTORY,
    CONV_KERNEL,
    DEVICE,
    HAS_TREE_KERNELS,
    HF_CONFIG,
    NON_ADJACENT_CHILD,
    OTHER_SIZE_TREES,
    SKIP_REASON,
    STAR,
    VerifyStep,
    assert_within_bf16_rounding,
    differing,
    root_path,
    state_slots,
    tree_server_config,
)

if not HAS_TREE_KERNELS:
    pytest.skip(SKIP_REASON, allow_module_level=True)

from vllm.config import VllmConfig, set_current_vllm_config  # noqa: E402
from vllm.config.compilation import CUDAGraphMode  # noqa: E402
from vllm.config.mamba import MambaBackendEnum, MambaConfig  # noqa: E402
from vllm.distributed import parallel_state  # noqa: E402
from vllm.forward_context import set_forward_context  # noqa: E402
from vllm.model_executor.layers.attention import Attention  # noqa: E402
from vllm.model_executor.layers.mamba.mamba_mixer2 import (  # noqa: E402
    MAMBA2_IN_PROJ_SLICES,
)
from vllm.model_executor.layers.mamba.mamba_utils import (  # noqa: E402
    is_conv_state_dim_first,
)
from vllm.model_executor.layers.mamba.ops import ssu_dispatch  # noqa: E402
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry  # noqa: E402
from vllm.models.nemotron_h.common.model_state import NemotronHModelState  # noqa: E402
from vllm.models.nemotron_h.nvidia.ops.cute_dsl.tree_attention_window import (  # noqa: E402
    _TREE_ATTENTION_WINDOW_KERNEL,
)
from vllm.models.nemotron_h.nvidia.ops.cute_dsl.tree_causal_conv1d import (  # noqa: E402
    _TREE_CAUSAL_CONV1D_KERNEL,
)
from vllm.models.nemotron_h.nvidia.ops.cute_dsl.tree_ssu import (  # noqa: E402
    _TREE_SSU_KERNEL,
)
from vllm.models.nemotron_h.nvidia.tree_attention import (  # noqa: E402
    TreeVerifyFlashInferBackend,
)
from vllm.models.nemotron_h.nvidia.tree_mamba import (  # noqa: E402
    TreeMambaMixer2,
    TreeVerifyMamba2AttentionBackend,
)
from vllm.utils.torch_utils import set_default_torch_dtype  # noqa: E402
from vllm.v1.attention.backends.flashinfer import FlashInferBackend  # noqa: E402
from vllm.v1.attention.backends.mamba2_attn import (  # noqa: E402
    Mamba2AttentionBackend,
    Mamba2AttentionMetadata,
    Mamba2AttentionMetadataBuilder,
)
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID  # noqa: E402
from vllm.v1.worker.gpu.attn_utils import check_spec_tree_support  # noqa: E402

DTYPE = torch.bfloat16
MAMBA, ATTENTION = "mamba", "attention"

# The Mamba2 layer of Nemotron-H, from the defaults of its config, with a conv
# of `CONV_KERNEL` taps.
NUM_HEADS = HF_CONFIG.mamba_num_heads
HEAD_DIM = HF_CONFIG.mamba_head_dim
STATE_SIZE = HF_CONFIG.ssm_state_size
NUM_GROUPS = HF_CONFIG.n_groups
INTERMEDIATE = NUM_HEADS * HEAD_DIM
CONV_DIM = INTERMEDIATE + 2 * NUM_GROUPS * STATE_SIZE
# Columns of a conv line: the history that stays, then one per verify row.
FIRST_ROW_COLUMN = CONV_HISTORY - 1
# Tokens that the request accepted in the step before.
NUM_ACCEPTED = 3
# Bounds of the kernel tests (`test_tree_ssu.py`) on the share of elements
# whose bits differ from the stock chain.
OUTPUT_MAX_DIFFERING = 2e-3
STATE_MAX_DIFFERING = 1e-3


class MambaLayer:
    """A Mamba2 layer of Nemotron-H with its caches, built under the server
    configuration `vllm_config` as a worker builds it: the layer takes the
    rows of a tree step from the configuration."""

    def __init__(
        self, monkeypatch: pytest.MonkeyPatch, vllm_config: VllmConfig
    ) -> None:
        self.config = vllm_config
        self.num_nodes = num_nodes = vllm_config.num_speculative_tokens + 1
        mamba_config = self.config.mamba_config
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
            conv_kernel_size=CONV_KERNEL,
            intermediate_size=INTERMEDIATE,
            use_conv_bias=True,
            use_bias=False,
            n_groups=NUM_GROUPS,
            num_heads=NUM_HEADS,
            head_dim=HEAD_DIM,
            model_config=SimpleNamespace(dtype=DTYPE),
            cache_config=self.config.cache_config,
            prefix=MAMBA,
        )
        with (
            set_current_vllm_config(self.config),
            set_default_torch_dtype(DTYPE),
            torch.device(DEVICE),
        ):
            self.mixer = layer = TreeMambaMixer2(**mixer_args)
        for weight in (layer.conv_weights, layer.conv1d.bias, layer.D, layer.dt_bias):
            weight.copy_(self.randn(*weight.shape))
        layer.A.copy_(-self.randn(NUM_HEADS).float().abs() - 0.5)

        # The pool: the null block 0, then the state slots of the request,
        # which it holds in an order that is not the order of its rows.
        num_blocks = 1 + num_nodes
        conv_columns = FIRST_ROW_COLUMN + num_nodes
        conv_shape = (
            (num_blocks, CONV_DIM, conv_columns)
            if is_conv_state_dim_first()
            else (num_blocks, conv_columns, CONV_DIM)
        )
        layer.kv_cache = (
            self.randn(*conv_shape),
            self.randn(num_blocks, NUM_HEADS, HEAD_DIM, STATE_SIZE),
        )
        self.slots = state_slots(num_nodes)
        self.state_indices = torch.tensor(
            [self.slots], dtype=torch.int32, device=DEVICE
        )
        self.num_accepted_tokens = torch.zeros(1, dtype=torch.int32, device=DEVICE)
        self.seq_lens = torch.full((1,), 100, dtype=torch.int32, device=DEVICE)

    def randn(self, *shape: int) -> torch.Tensor:
        return torch.randn(shape, device=DEVICE, generator=self._generator).to(DTYPE)

    def rows(self) -> torch.Tensor:
        """The projected states of the rows of a step."""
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
    """The attention layer of a `VerifyStep` as the model state finds it: its
    tree path is in the backend implementation."""

    def __init__(self, step: VerifyStep) -> None:
        nn.Module.__init__(self)
        self.impl = step.impl
        self.kv_cache = step.kv_cache


class Step:
    """A step of the tree `parent` behind `prefix_len` committed tokens, on
    one Mamba2 layer and one attention layer behind a `NemotronHModelState`.

    The sizes of the step come from where a server has them. Its
    configuration gives the number of nodes, to the two layers when they are
    built and to the model state for its tree state; the conv kernel in the
    config of the model gives the conv history, to the Mamba2 layer as its
    kernel size and to the model state for its tree state."""

    def __init__(
        self, monkeypatch: pytest.MonkeyPatch, parent: tuple[int, ...], prefix_len: int
    ) -> None:
        num_nodes = len(parent)
        flashinfer = MambaConfig(backend=MambaBackendEnum.FLASHINFER)
        vllm_config = tree_server_config(num_nodes, mamba_config=flashinfer)
        self.mamba = MambaLayer(monkeypatch, vllm_config)
        self.attention = VerifyStep(parent, prefix_len, vllm_config)
        model = nn.Module()
        model.mamba = self.mamba.mixer
        model.attention = AttentionLayer(self.attention)
        layers = {MAMBA: model.mamba, ATTENTION: model.attention}
        # The fields of the server configuration that the tree verification
        # of the model state reads.
        config = SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=1),
            speculative_config=vllm_config.speculative_config,
            compilation_config=SimpleNamespace(
                cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
                static_forward_context=layers,
            ),
        )
        # The model state without its constructor: the fields that its tree
        # verification reads, then those that the Mamba-hybrid state reads
        # when the caches are bound. `use_replayssm` and the two flags are
        # False so that it assigns no ReplaySSM planners and returns before it
        # builds its prefix-caching and ReplaySSM context, which a tree step
        # does not read.
        self.state = state = object.__new__(NemotronHModelState)
        state.vllm_config = config
        state.model_config = SimpleNamespace(hf_text_config=HF_CONFIG)
        state.model = model
        state.device = DEVICE
        state.cache_config = SimpleNamespace(use_replayssm=False)
        state.prefix_caching = False
        state._use_replayssm_trackers = False
        state.bind_tree_layers()
        self.tree = self.attention.tree = state.tree
        # Each layer in a cache group of its own. No hook that the step runs
        # reads the block tables.
        groups = [SimpleNamespace(layer_names=[name]) for name in layers]
        state.initialize_kv_cache(
            SimpleNamespace(kv_cache_groups=groups), SimpleNamespace()
        )

        # What a worker does before the forward of a tree step: the runner
        # hands the batch the parents that it verifies the rows along, the
        # drafter's tree, and the model state decides and prepares the step.
        self.batch = batch = SimpleNamespace(
            num_reqs=1,
            num_tokens=num_nodes,
            num_scheduled_tokens=np.array([num_nodes]),
            num_draft_tokens=num_nodes - 1,
            has_prefill=False,
            decode_graph_eligible=True,
            input_ids=torch.arange(num_nodes, dtype=torch.int32, device=DEVICE),
            logits_indices=torch.arange(num_nodes, device=DEVICE),
            seq_lens=self.attention.seq_lens,
            spec_tree_parents=torch.tensor([parent], dtype=torch.int32, device=DEVICE),
            # Set by the tree sampler of the runner.
            spec_tree_path=None,
        )
        metadata = {
            MAMBA: self.mamba.metadata(num_nodes),
            ATTENTION: self.attention.metadata,
        }
        # The slot mappings of the step, a row per cache group: the Mamba2
        # layer has no cache slots.
        slot_mappings = torch.full(
            (len(groups), num_nodes), -1, dtype=torch.int64, device=DEVICE
        )
        slot_mappings[list(layers).index(ATTENTION)] = self.attention.slot_mapping
        self.state.record_tree_step(batch, metadata, slot_mappings)
        assert self.tree.active


def accept(step: Step, path: list[int]) -> None:
    """What a worker does after the forward when the request accepts `path`:
    the tree sampler of the runner leaves the path in the batch, in a buffer
    whose entries from the length of the path on are the identity, and the
    model state commits it with the number of sampled tokens."""
    rows = [*path, *range(len(path), step.tree.num_nodes)]
    step.batch.spec_tree_path = torch.tensor([rows], dtype=torch.int32, device=DEVICE)
    num_sampled = torch.tensor([len(path)], dtype=torch.int32, device=DEVICE)
    step.state.commit_tree_step(num_sampled)


def conv_line(caches: tuple[torch.Tensor, ...], line: int) -> torch.Tensor:
    """The conv line `line` as (dim, columns)."""
    conv_state = caches[0] if is_conv_state_dim_first() else caches[0].transpose(1, 2)
    return conv_state[line]


@pytest.mark.parametrize(
    ("parent", "accepted", "prefix_len"),
    [
        # 0-2-4-5-6: every accepted draft is off the path of first children
        # from the root, and moves across a page boundary of the key/value
        # cache.
        pytest.param(NON_ADJACENT_CHILD, 6, 60, id="non_adjacent_child"),
        # One draft accepted, behind a context shorter than the step.
        pytest.param(STAR, 5, 5, id="star"),
        # Trees of 5 and of 12 nodes, on layers built for that many rows: the
        # last node is accepted, across a page boundary of the key/value cache.
        *(
            pytest.param(tree, len(tree) - 1, 60, id=name)
            for name, tree in OTHER_SIZE_TREES.items()
        ),
    ],
)
@torch.inference_mode()
def test_layers_verify_and_commit_a_tree_step(
    monkeypatch: pytest.MonkeyPatch,
    parent: tuple[int, ...],
    accepted: int,
    prefix_len: int,
) -> None:
    step = Step(monkeypatch, parent, prefix_len)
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
        assert_within_bf16_rounding(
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
    accept(step, path)
    _, chain_caches = mamba.chain_step(start, rows[path], NUM_ACCEPTED)
    columns = slice(0, FIRST_ROW_COLUMN + len(path))
    assert torch.equal(
        conv_line(caches, slots[0])[:, columns],
        conv_line(chain_caches, slots[0])[:, columns],
    )
    for depth in range(len(path)):
        assert_within_bf16_rounding(
            caches[1][slots[depth]], chain_caches[1][slots[depth]], STATE_MAX_DIFFERING
        )
    committed = attention.kv_cache.clone()
    attention.kv_cache.copy_(before)
    attention.write(attention.positions[: len(path)], nodes[path])
    assert torch.equal(committed, attention.kv_cache)


@pytest.mark.parametrize(
    "on_null_block",
    [pytest.param(False, id="request"), pytest.param(True, id="null_block")],
)
@torch.inference_mode()
def test_step_does_not_depend_on_unwritten_memory(
    monkeypatch: pytest.MonkeyPatch, on_null_block: bool
) -> None:
    """The Mamba2 layer takes the tensor of the conv outputs of a tree step
    from the allocator, which may hand out memory that holds anything. Whatever
    it holds, a request gets the same output rows and caches. So does a
    request on the null block, the request of a capture or another dummy
    batch: its output rows are finite and no cache is written."""
    step = Step(monkeypatch, NON_ADJACENT_CHILD, 60)
    mamba = step.mamba
    caches = mamba.mixer.kv_cache
    start = tuple(cache.clone() for cache in caches)
    rows = mamba.rows()
    if on_null_block:
        mamba.state_indices.fill_(NULL_BLOCK_ID)

    # From here on `Tensor.new_empty`, with which the layer allocates, returns
    # memory that holds `held["value"]`.
    held = {"value": 0.0, "tensors": 0}
    new_empty = torch.Tensor.new_empty

    def filled_new_empty(tensor: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        held["tensors"] += 1
        return new_empty(tensor, *args, **kwargs).fill_(held["value"])

    monkeypatch.setattr(torch.Tensor, "new_empty", filled_new_empty)

    def run(value: float) -> tuple[torch.Tensor, ...]:
        """The output rows of the step from the start caches and the caches
        it leaves, on memory that holds `value`."""
        for cache, saved in zip(caches, start):
            cache.copy_(saved)
        held.update(value=value, tensors=0)
        output = mamba.step(rows, NUM_ACCEPTED)
        # The step took its tensor from the patched allocator.
        assert held["tensors"] >= 1
        return output, *(cache.clone() for cache in caches)

    on_nan, on_large = run(float("nan")), run(1e4)
    assert torch.isfinite(on_nan[0].float()).all()
    for tensor, expected in zip(on_large, on_nan):
        assert differing(tensor, expected) == 0
    # A request writes its conv line and its states; a request on the null
    # block writes no cache.
    for cache, saved in zip(on_nan[1:], start):
        assert (differing(cache, saved) == 0) == on_null_block


@torch.inference_mode()
def test_tree_step_takes_rows_without_the_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """With one fused input projection the rows of a step hold the gate up
    front, which the layer slices off. An input projection that is split by
    weight format hands the layer the rows of the conv and the state update
    without the gate: the tree step then takes them as they are, and gives
    the output rows and the caches of the step on the fused rows."""
    step = Step(monkeypatch, NON_ADJACENT_CHILD, 60)
    mamba = step.mamba
    caches = mamba.mixer.kv_cache
    start = tuple(cache.clone() for cache in caches)
    rows = mamba.rows()

    def run(projected: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """The output rows of the step on the rows `projected` from the start
        caches, and the caches it leaves."""
        for cache, saved in zip(caches, start):
            cache.copy_(saved)
        output = mamba.step(projected, NUM_ACCEPTED)
        return output, *(cache.clone() for cache in caches)

    fused = run(rows)
    # The step writes the conv line and the states of the request.
    for cache, saved in zip(fused[1:], start):
        assert differing(cache, saved) > 0
    # The gate in a group of its own, then the slices that the step reads.
    groups = [MAMBA2_IN_PROJ_SLICES[:1], MAMBA2_IN_PROJ_SLICES[1:]]
    monkeypatch.setattr(mamba.mixer, "in_proj_groups", groups)
    split = run(rows[:, INTERMEDIATE:].contiguous())
    for tensor, expected in zip(split, fused):
        assert differing(tensor, expected) == 0


@torch.inference_mode()
def test_backends_of_the_tree_layers_verify_trees(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The runner refuses a speculator that drafts trees unless the backend
    of every target layer declares that it verifies them. The tree mixer
    answers with a subclass of the stock Mamba2 backend that declares it and
    builds the stock metadata; the tree backend of the attention layers
    declares it too. With the two the check of the runner passes, and with a
    stock backend in place of either it names that backend."""
    flashinfer = MambaConfig(backend=MambaBackendEnum.FLASHINFER)
    vllm_config = tree_server_config(len(STAR), mamba_config=flashinfer)
    mamba_backend = MambaLayer(monkeypatch, vllm_config).mixer.get_attn_backend()

    assert mamba_backend is TreeVerifyMamba2AttentionBackend
    assert issubclass(mamba_backend, Mamba2AttentionBackend)
    assert mamba_backend.get_builder_cls() is Mamba2AttentionMetadataBuilder
    assert mamba_backend.supports_spec_tree_verify
    assert TreeVerifyFlashInferBackend.supports_spec_tree_verify
    assert not Mamba2AttentionBackend.supports_spec_tree_verify
    assert not FlashInferBackend.supports_spec_tree_verify

    def attn_groups(mamba_cls, attention_cls):
        """A cache group per layer, as the fields that the check reads."""
        backends = {MAMBA: mamba_cls, ATTENTION: attention_cls}
        return [
            [SimpleNamespace(backend=backend, layer_names=[name])]
            for name, backend in backends.items()
        ]

    layers = {MAMBA, ATTENTION}
    tree_attention = TreeVerifyFlashInferBackend
    check_spec_tree_support(attn_groups(mamba_backend, tree_attention), layers)
    with pytest.raises(ValueError, match="MAMBA2_ATTN do not verify them"):
        check_spec_tree_support(
            attn_groups(Mamba2AttentionBackend, tree_attention), layers
        )
    with pytest.raises(ValueError, match="FLASHINFER do not verify them"):
        check_spec_tree_support(attn_groups(mamba_backend, FlashInferBackend), layers)


@pytest.mark.parametrize(
    "parent",
    [
        pytest.param(NON_ADJACENT_CHILD, id="8_nodes"),
        pytest.param(OTHER_SIZE_TREES["5_nodes-random_0"], id="5_nodes"),
    ],
)
@torch.inference_mode()
def test_tree_step_compiles_no_kernel_after_warmup(
    monkeypatch: pytest.MonkeyPatch, parent: tuple[int, ...]
) -> None:
    """The keys that the layers register for warm-up are those a step launches.

    The layers register when they are built, with the sizes they take from the
    server configuration and the conv kernel of the model; a step launches
    with the sizes of the tables of the model state's tree. Also for a server
    whose trees have another number of nodes."""
    kernels = (
        _TREE_CAUSAL_CONV1D_KERNEL,
        _TREE_SSU_KERNEL,
        _TREE_ATTENTION_WINDOW_KERNEL,
    )
    for kernel in kernels:
        monkeypatch.setattr(kernel, "_compiled_cache", {})
    registry = JitWarmupRegistry(VllmConfig())
    with registry.activate():
        step = Step(monkeypatch, parent, 60)
    registry.warmup()

    def fail(compile_key):
        raise AssertionError(f"compiled {compile_key} in a step")

    for kernel in kernels:
        monkeypatch.setattr(kernel, "compile", fail)
    step.mamba.step(step.mamba.rows(), NUM_ACCEPTED)
    step.attention.tree_rows()
