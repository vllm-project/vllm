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

import random
from math import prod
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
    random_tree,
    rel_rms,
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
from vllm.v1.kv_cache_interface import MambaSpec  # noqa: E402
from vllm.v1.worker.gpu.attn_utils import check_spec_tree_support  # noqa: E402
from vllm.v1.worker.replayssm_utils import ReplaySSMModelContext  # noqa: E402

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
        self.replayssm_scratch = None
        if layer.use_replayssm:
            self._bind_replayssm_page(monkeypatch, num_blocks)

    def _bind_replayssm_page(
        self, monkeypatch: pytest.MonkeyPatch, num_blocks: int
    ) -> None:
        """With FlashInfer ReplaySSM: the states of the layer in cache pages
        as a worker binds them (conv, SSM, the x, B and dt rings, the ring
        trackers), random but for empty trackers; the request's one state
        slot; and FlashInfer's kernel for the stock step."""
        from flashinfer.mamba.checkpointing_ssu import (
            allocate_checkpointing_ssu_scratch,
            checkpointing_ssu,
        )

        layer = self.mixer
        page_bytes = sum(
            prod(shape) * dtype.itemsize
            for shape, dtype in zip(layer.get_state_shape(), layer.get_state_dtype())
        )
        # 16-byte aligned pages, as FlashInfer reads them.
        page_bytes = -(-page_bytes // 16) * 16
        layer.bind_kv_cache(
            torch.zeros(num_blocks, 1, 1, page_bytes, dtype=torch.int8, device=DEVICE)
        )
        for cache in layer.kv_cache[:4]:
            cache.copy_(self.randn(*cache.shape))
        # dt is stored after its softplus.
        layer.kv_cache[4].uniform_(0.0, 1.0, generator=self._generator)
        self.state_indices = self.state_indices[:, :1].contiguous()
        monkeypatch.setattr(
            ssu_dispatch, "_flashinfer_replayssm_kernel", checkpointing_ssu
        )
        self.replayssm_scratch = allocate_checkpointing_ssu_scratch(
            batch_size=1,
            num_heads=NUM_HEADS,
            num_predicted_tokens=self.num_nodes,
            max_window=layer.replayssm_buffer_len,
            dtype=DTYPE,
            device=DEVICE,
        )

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
            replayssm_scratch=self.replayssm_scratch,
            replayssm_state_indices_d=(
                None if self.replayssm_scratch is None else self.state_indices[:, 0]
            ),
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


def accept(state: NemotronHModelState, batch: SimpleNamespace, path: list[int]) -> None:
    """What a worker does after the forward when the request accepts `path`:
    the tree sampler of the runner leaves the path in the batch, in a buffer
    whose entries from the length of the path on are the identity, and the
    model state commits it with the number of sampled tokens."""
    rows = [*path, *range(len(path), state.tree.num_nodes)]
    batch.spec_tree_path = torch.tensor([rows], dtype=torch.int32, device=DEVICE)
    num_sampled = torch.tensor([len(path)], dtype=torch.int32, device=DEVICE)
    state.commit_tree_step(num_sampled)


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
    accept(step.state, step.batch, path)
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


def ring_rows(
    caches: tuple[torch.Tensor, ...], slot: int, rows: list[int]
) -> list[torch.Tensor]:
    """The x, B and dt rows of the ring of `slot`."""
    return [ring[slot][:, rows] for ring in caches[2:5]]


def put_path_in_chain_order(
    caches: tuple[torch.Tensor, ...], slot: int, base: int, path: list[int]
) -> None:
    """The ring rows of `path`, which a tree step appended in node order from
    row `base` on, in chain order: row `base + path[k]` to `base + k`."""
    ring_len = caches[2].shape[2]
    src = [(base + node) % ring_len for node in path]
    dst = [(base + k) % ring_len for k in range(len(path))]
    for ring in caches[2:5]:
        ring[slot][:, dst] = ring[slot][:, src]


@pytest.mark.skipif(
    not ssu_dispatch.flashinfer_replayssm_supports_trees(),
    reason="needs a FlashInfer whose checkpointing_ssu takes tree_mask",
)
@torch.inference_mode()
def test_tree_steps_with_replayssm_match_the_replayssm_chain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Steps of 12-node trees on a Mamba2 layer with FlashInfer ReplaySSM, as
    a server runs them: the layer verifies the tree in FlashInfer's state
    update from the checkpoint and the ring of the request's one state slot,
    the add-on commits the ring rows and conv columns of the accepted path and
    the stock ring trackers advance. Each step continues the caches of the
    last one and is compared with the stock ReplaySSM step from the same
    caches: the output row of every node with the chain on its root path, and
    after the commit the chain on the accepted path: the ring rows that the
    trackers then hold, the conv line and the state of the slot. The steps
    cross checkpoints and the end of the ring."""
    num_nodes = 12
    flashinfer = MambaConfig(backend=MambaBackendEnum.FLASHINFER)
    vllm_config = tree_server_config(num_nodes, mamba_config=flashinfer)
    # Set after the fact: the configuration checks it against a model.
    vllm_config.cache_config.use_replayssm = True
    mamba = MambaLayer(monkeypatch, vllm_config)
    layer = mamba.mixer
    caches = layer.kv_cache
    (live,) = mamba.state_indices[0].tolist()
    ring_len = caches[2].shape[2]
    trackers = caches[5]
    window = ring_len - num_nodes
    # A committed history that wraps around the end of the ring.
    trackers[live] = torch.tensor([ring_len - 3, 5], dtype=torch.int32)
    model = nn.Module()
    model.mamba = layer
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=1),
        speculative_config=vllm_config.speculative_config,
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
            static_forward_context={MAMBA: layer},
        ),
    )
    # The model state without its constructor, as in `Step`: its own
    # ReplaySSM context stays off, the test updates the trackers below.
    state = object.__new__(NemotronHModelState)
    state.vllm_config = config
    state.model_config = SimpleNamespace(hf_text_config=HF_CONFIG)
    state.model = model
    state.device = DEVICE
    state.cache_config = SimpleNamespace(use_replayssm=False)
    state.prefix_caching = False
    state._use_replayssm_trackers = False
    state.bind_tree_layers()
    state.initialize_kv_cache(
        SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=[MAMBA])]),
        SimpleNamespace(),
    )
    tree = state.tree
    # The model state's tracker update.
    spec = MambaSpec(
        block_size=256,
        shapes=tuple(layer.get_state_shape()),
        dtypes=tuple(layer.get_state_dtype()),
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
        parent = random_tree(step, num_nodes)
        before = tuple(cache.clone() for cache in caches)
        start, committed = trackers[live].tolist()
        checkpoint = committed + num_nodes > window
        checkpoints += checkpoint
        wraps += start + committed + num_nodes > ring_len
        batch = SimpleNamespace(
            num_reqs=1,
            num_tokens=num_nodes,
            num_scheduled_tokens=np.array([num_nodes]),
            num_draft_tokens=num_nodes - 1,
            has_prefill=False,
            decode_graph_eligible=True,
            seq_lens=mamba.seq_lens,
            input_ids=torch.arange(num_nodes, dtype=torch.int32, device=DEVICE),
            logits_indices=torch.arange(num_nodes, device=DEVICE),
            spec_tree_parents=torch.tensor([parent], dtype=torch.int32, device=DEVICE),
            spec_tree_path=None,
        )
        slot_mappings = torch.full((1, num_nodes), -1, dtype=torch.int64, device=DEVICE)
        state.record_tree_step(batch, {MAMBA: mamba.metadata(num_nodes)}, slot_mappings)
        assert tree.active
        rows = mamba.rows()
        output = mamba.step(rows, num_accepted)

        for node in range(num_nodes):
            chain_output, _ = mamba.chain_step(
                before, rows[root_path(parent, node)], num_accepted
            )
            # FlashInfer's step multiplies bf16 operands.
            assert rel_rms(output[node], chain_output[-1]) < 1e-2, (step, node)

        path = root_path(parent, rng.randrange(num_nodes))
        # The rows of the step in the ring, the path's moved as bytes.
        moved = tuple(cache.clone() for cache in caches)
        put_path_in_chain_order(moved, live, start + committed, path)
        accept(state, batch, path)
        _, chain_caches = mamba.chain_step(before, rows[path], num_accepted)
        # FlashInfer's chain step of all N rows checkpoints as the tree step
        # does, and writes the state after the committed rows.
        if checkpoint:
            _, flushed = mamba.chain_step(before, rows.clone(), num_accepted)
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
        # now hold has the rows of earlier steps and those of the path in
        # chain order: those that the commit moved, bit for bit, and those of
        # the chain step (the tree conv's outputs are within bf16 rounding of
        # the stock conv's).
        next_start, next_committed = trackers[live].tolist()
        assert (next_start, next_committed) == (
            ((start + committed) % ring_len, len(path))
            if checkpoint
            else (start, committed + len(path))
        )
        held = [(next_start + i) % ring_len for i in range(next_committed)]
        for tree_row, moved_row in zip(
            ring_rows(caches, live, held), ring_rows(moved, live, held)
        ):
            assert torch.equal(tree_row, moved_row), step
        for tree_row, chain_row in zip(
            ring_rows(caches, live, held), ring_rows(chain_caches, live, held)
        ):
            if tree_row.dtype == torch.float32:
                torch.testing.assert_close(tree_row, chain_row, rtol=1e-5, atol=1e-6)
            else:
                assert_within_bf16_rounding(tree_row, chain_row, OUTPUT_MAX_DIFFERING)
        columns = slice(0, FIRST_ROW_COLUMN + len(path))
        assert torch.equal(
            conv_line(caches, live)[:, columns],
            conv_line(chain_caches, live)[:, columns],
        )
        # A checkpoint leaves the committed state in the slot, as FlashInfer's
        # chain step does (the tree mask changes only the rows of the step).
        # Otherwise the slot keeps the checkpoint.
        if checkpoint:
            assert torch.equal(caches[1][live], flushed[1][live]), step
        else:
            assert torch.equal(caches[1][live], before[1][live])
    assert checkpoints and checkpoints < 8 and wraps
