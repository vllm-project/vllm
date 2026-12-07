# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The SoloSpec Mamba2 mixer of Nemotron-H against the stock `MambaMixer2`."""

from math import prod

import pytest
import torch
from transformers import NemotronHConfig

from tests.models.nemotron_h.utils import requires_tree_kernels
from vllm.config import ModelConfig, SpeculativeConfig, get_current_vllm_config
from vllm.config.mamba import MambaBackendEnum, MambaConfig
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.mamba.mamba_mixer2 import MambaMixer2
from vllm.model_executor.layers.mamba.mamba_utils import get_conv_state_layout
from vllm.model_executor.layers.mamba.ops.ssu_dispatch import (
    initialize_mamba_ssu_backend,
)
from vllm.models.nemotron_h.common.solospec_mamba import (
    SoloSpecMambaDraftBuffers,
    SoloSpecMambaMixer2,
)
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.attention.backends.mamba2_attn import Mamba2AttentionMetadata
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup, MambaSpec

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

NUM_SPEC = 7
BLOCK_LEN = 1 + NUM_SPEC
# Tokens that the last verification accepted for each request. The last request
# is the padding of a CUDA graph batch.
NUM_ACCEPTED = [1, 3, 8, 5, 1]


def _make_layers(
    tmp_path,
    backend: MambaBackendEnum = MambaBackendEnum.TRITON,
    draft_cls: type[SoloSpecMambaMixer2] = SoloSpecMambaMixer2,
) -> tuple[SoloSpecMambaMixer2, MambaMixer2, SoloSpecMambaDraftBuffers]:
    """A SoloSpec layer of class `draft_cls` and a stock Mamba2 layer of
    Nemotron-H with equal weights and caches, and the draft buffers of their
    cache spec."""
    config = NemotronHConfig()
    config.save_pretrained(tmp_path)
    vllm_config = get_current_vllm_config()
    vllm_config.model_config = ModelConfig(model=str(tmp_path), dtype=torch.bfloat16)
    vllm_config.speculative_config = SpeculativeConfig(
        method="ngram", num_speculative_tokens=NUM_SPEC
    )
    vllm_config.mamba_config = MambaConfig(backend=backend)
    layer_classes: tuple[type[MambaMixer2], ...] = (draft_cls, MambaMixer2)
    with set_default_torch_dtype(torch.bfloat16), torch.device("cuda"):
        draft, stock = (
            cls(
                hidden_size=config.hidden_size,
                ssm_state_size=config.ssm_state_size,
                conv_kernel_size=config.conv_kernel,
                intermediate_size=config.mamba_num_heads * config.mamba_head_dim,
                use_conv_bias=config.use_conv_bias,
                use_bias=config.use_bias,
                n_groups=config.n_groups,
                num_heads=config.mamba_num_heads,
                head_dim=config.mamba_head_dim,
                rms_norm_eps=config.layer_norm_epsilon,
                activation=config.mamba_hidden_act,
                model_config=vllm_config.model_config,
                cache_config=vllm_config.cache_config,
                prefix=f"model.layers.{i}.mixer",
            )
            for i, cls in enumerate(layer_classes)
        )
    torch.manual_seed(0)
    draft.conv1d.weight.data.normal_(std=0.5)
    draft.conv1d.bias.data.normal_(std=0.1)
    draft.A.data.uniform_(-1.0, -0.1)
    draft.D.data.normal_()
    draft.dt_bias.data.normal_(std=0.5)
    stock.load_state_dict(draft.state_dict())

    # Block 0 is the null block; each request has 1 + NUM_SPEC blocks.
    num_blocks = 1 + len(NUM_ACCEPTED) * BLOCK_LEN
    shapes, dtypes = tuple(draft.get_state_shape()), draft.get_state_dtype()
    page_bytes = sum(prod(s) * d.itemsize for s, d in zip(shapes, dtypes))
    pages = torch.zeros(num_blocks, 1, 1, page_bytes, dtype=torch.int8, device="cuda")
    draft.bind_kv_cache(pages)
    for state in draft.kv_cache:
        state.normal_()
    stock.bind_kv_cache(pages.clone())

    spec = MambaSpec(
        block_size=vllm_config.cache_config.block_size, shapes=shapes, dtypes=dtypes
    )
    initialize_mamba_ssu_backend(
        vllm_config.mamba_config,
        KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=[],
            kv_cache_groups=[
                KVCacheGroup.from_layers(
                    {draft.prefix: MambaManager.layer_config(spec)}
                )
            ],
        ),
    )
    buffers = SoloSpecMambaDraftBuffers(
        max_num_reqs=8, num_spec_tokens=NUM_SPEC, device=torch.device("cuda")
    )
    return draft, stock, buffers


def _state_indices(padding: int) -> torch.Tensor:
    """The state blocks of each request, with request `padding` as padding."""
    state_indices = 1 + torch.arange(
        len(NUM_ACCEPTED) * BLOCK_LEN, dtype=torch.int32, device="cuda"
    ).view(-1, BLOCK_LEN)
    state_indices[padding] = NULL_BLOCK_ID
    return state_indices


def _verify_metadata() -> Mamba2AttentionMetadata:
    """Metadata of a verification step: `BLOCK_LEN` rows per request."""
    num_reqs = len(NUM_ACCEPTED)
    return Mamba2AttentionMetadata(
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=num_reqs,
        num_decode_tokens=num_reqs * BLOCK_LEN,
        num_reqs=num_reqs,
        has_initial_states_p=None,
        query_start_loc_p=None,
        state_indices_tensor_p=None,
        state_indices_tensor_d=_state_indices(padding=-1),
        query_start_loc_d=BLOCK_LEN
        * torch.arange(num_reqs + 1, dtype=torch.int32, device="cuda"),
        num_accepted_tokens=torch.tensor(
            NUM_ACCEPTED, dtype=torch.int32, device="cuda"
        ),
        seq_lens=torch.zeros(num_reqs, dtype=torch.int32, device="cuda"),
    )


def _projected_states(layer: MambaMixer2) -> torch.Tensor:
    """Random `in_proj` outputs for the rows of `_verify_metadata`."""
    size = layer.tped_intermediate_size + layer.tped_conv_size + layer.tped_dt_size
    return torch.randn(
        len(NUM_ACCEPTED) * BLOCK_LEN, size, dtype=torch.bfloat16, device="cuda"
    )


def _new_output(layer: MambaMixer2) -> torch.Tensor:
    """The zeroed SSM output of `_projected_states(layer)`."""
    return torch.zeros(
        len(NUM_ACCEPTED) * BLOCK_LEN,
        layer.num_heads // layer.tp_size * layer.head_dim,
        dtype=torch.bfloat16,
        device="cuda",
    )


def _run(layer: MambaMixer2, metadata, projected_states: torch.Tensor):
    """The SSM output of `layer` on a copy of `projected_states`."""
    output = _new_output(layer)
    with set_forward_context({layer.prefix: metadata}, get_current_vllm_config()):
        layer.conv_ssm_forward(projected_states.clone(), output)
    return output


@torch.inference_mode()
def test_verification_equals_stock(dist_init, tmp_path):
    """Outside a read-only pass the layer is `MambaMixer2`: a verification step
    gives the same outputs and stores the same conv and SSM states."""
    draft, stock, _ = _make_layers(tmp_path)
    metadata = _verify_metadata()
    projected_states = _projected_states(draft)
    before = [state.clone() for state in draft.kv_cache]

    output = _run(draft, metadata, projected_states)

    assert torch.equal(output, _run(stock, metadata, projected_states))
    for old, new, expected in zip(before, draft.kv_cache, stock.kv_cache):
        assert torch.equal(new, expected)
        assert not torch.equal(new, old)


@pytest.fixture
def conv_layout(request, monkeypatch):
    """The conv state layout of the test, `SD` or `DS`."""
    monkeypatch.setenv("VLLM_SSM_CONV_STATE_LAYOUT", request.param)
    get_conv_state_layout.cache_clear()
    yield request.param
    get_conv_state_layout.cache_clear()


@pytest.mark.parametrize("conv_layout", ["SD", "DS"], indirect=True)
@pytest.mark.parametrize(
    "backend", [MambaBackendEnum.TRITON, MambaBackendEnum.FLASHINFER]
)
@torch.inference_mode()
def test_read_only_pass_equals_stock_and_keeps_the_cache(
    dist_init, tmp_path, backend, conv_layout
):
    """A read-only pass gives the outputs of a stock verification that starts
    from the same committed states, and stores no conv or SSM state, in both
    conv state layouts."""
    if backend == MambaBackendEnum.FLASHINFER:
        pytest.importorskip("flashinfer.mamba")
    draft, stock, buffers = _make_layers(tmp_path, backend)
    metadata = _verify_metadata()
    projected_states = _projected_states(draft)
    before = [state.clone() for state in draft.kv_cache]

    output = _run(draft, buffers.read_only(metadata), projected_states)

    expected = _run(stock, metadata, projected_states)
    assert torch.equal(output, expected)
    for old, new, verified in zip(before, draft.kv_cache, stock.kv_cache):
        assert torch.equal(new, old)
        assert not torch.equal(verified, old)


@requires_tree_kernels
@torch.inference_mode()
def test_tree_layer_runs_the_read_only_pass(dist_init, tmp_path):
    """With a tree head, the layer also verifies draft trees. While the last
    verify step was a tree step (`tree.active`), a read-only pass still starts
    from the committed states, gives the stock outputs and stores nothing."""
    from vllm.models.nemotron_h.nvidia.solospec_tree import SoloSpecTreeMambaMixer2
    from vllm.v1.worker.gpu.spec_decode.tree_utils.tree import TreeState

    draft, stock, buffers = _make_layers(
        tmp_path, MambaBackendEnum.FLASHINFER, SoloSpecTreeMambaMixer2
    )
    assert isinstance(draft, SoloSpecTreeMambaMixer2)
    tree = TreeState(1, torch.device("cuda"), BLOCK_LEN, draft.conv_kernel_size - 1)
    draft.bind_tree(tree)
    tree.active = True
    metadata = _verify_metadata()
    projected_states = _projected_states(draft)
    before = [state.clone() for state in draft.kv_cache]

    output = _run(draft, buffers.read_only(metadata), projected_states)

    assert torch.equal(output, _run(stock, metadata, projected_states))
    for old, new in zip(before, draft.kv_cache):
        assert torch.equal(new, old)


@torch.inference_mode()
def test_read_only_pass_in_a_cuda_graph(dist_init, tmp_path):
    """A captured read-only pass reads its persistent buffers: replayed with new
    inputs, committed counts, state blocks, padding and states, it still gives
    the stock outputs and stores nothing."""
    draft, stock, buffers = _make_layers(tmp_path)
    metadata = _verify_metadata()
    projected_states = _projected_states(draft)
    output = _new_output(draft)

    def read_only_pass():
        """The pass as a CUDA graph captures it, metadata included."""
        read_only = {draft.prefix: buffers.read_only(metadata)}
        with set_forward_context(read_only, get_current_vllm_config()):
            draft.conv_ssm_forward(projected_states, output)

    # Compiles the kernels before the capture.
    read_only_pass()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        read_only_pass()

    new_projected_states = _projected_states(draft)
    projected_states.copy_(new_projected_states)
    num_accepted, state_indices = (
        metadata.num_accepted_tokens,
        metadata.state_indices_tensor_d,
    )
    assert num_accepted is not None and state_indices is not None
    num_accepted.copy_(torch.tensor([1, 8, 2, 4, 6], dtype=torch.int32))
    state_indices.copy_(_state_indices(padding=0))
    for state, stock_state in zip(draft.kv_cache, stock.kv_cache):
        state.normal_()
        stock_state.copy_(state)
    before = [state.clone() for state in draft.kv_cache]
    output.zero_()
    graph.replay()

    expected = _run(stock, metadata, new_projected_states)
    assert torch.equal(output, expected)
    for old, new in zip(before, draft.kv_cache):
        assert torch.equal(new, old)
