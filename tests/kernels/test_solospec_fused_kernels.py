# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The fused draft kernels of SoloSpec (csrc/solospec) against the layers' own
paths. The kernels are built for the SM100 family."""

import dataclasses
import json
from typing import cast

import pytest
import torch

from vllm import _custom_ops as ops
from vllm.config import ModelConfig, get_current_vllm_config
from vllm.config.mamba import MambaConfig
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.fused_moe.activation import activation_without_mul
from vllm.model_executor.layers.fused_moe.config import RoutedScaleMode
from vllm.model_executor.layers.fused_moe.layer import FusedMoEFactory
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.model_executor.layers.mamba.mamba_mixer2 import MambaMixer2
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.model_executor.layers.mamba.ops import ssu_dispatch
from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4Config
from vllm.model_executor.models.nemotron_h import NemotronHMLP
from vllm.models.nemotron_h.nvidia import solospec_fused_mamba as fused_mamba
from vllm.models.nemotron_h.nvidia import solospec_fused_moe as fused_moe
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.attention.backends.mamba2_attn import Mamba2AttentionMetadata
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup, MambaSpec
from vllm.v1.worker.gpu.spec_decode.solospec.config import SoloSpecOptions
from vllm.v1.worker.gpu.spec_decode.solospec.draft_pass import mark_draft_pass
from vllm.v1.worker.gpu.spec_decode.solospec.routing import DraftRouting

needs_sm100 = pytest.mark.skipif(
    not ops.solospec_fused_kernels_available()
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] not in (10, 11),
    reason="the fused draft kernels need an SM100 GPU and a build for it",
)

# The rule that the Nemotron-3.5-Lightning adapter is served with.
SHARED_OPTIONS = SoloSpecOptions(
    adapter_path="/adapter",
    moe_routing="shared",
    moe_shared_reserved=[(1, 2), (0, 2), (2, 1), (3, 1)],
    moe_shared_weight_power=0.8,
)


def _bf16_model_config(model_dir) -> ModelConfig:
    (model_dir / "config.json").write_text(
        json.dumps({"model_type": "gpt2", "torch_dtype": "bfloat16"})
    )
    return ModelConfig(model=str(model_dir))


# Every variant of the kernel: the mixers of Nemotron-3.5-Lightning (64 heads)
# and of Nemotron-3.5-Super (128 heads), each block length, with thread blocks
# of 320 threads (the blocks fit on the GPU at once) and of 256 threads (they do
# not).
@needs_sm100
@pytest.mark.parametrize("num_heads", [64, 128])
@pytest.mark.parametrize("block_len", [8, 12, 16])
@pytest.mark.parametrize("threads", [320, 256])
def test_fused_mamba_kernel_gives_the_output_of_the_mixers_own_path(
    dist_init, tmp_path, monkeypatch, num_heads, block_len, threads
):
    """In the Nemotron-H draft forward the kernel computes the convolution,
    the scan and the gated norm of a mixer. It reads the committed state of
    each request, or the scan state from slots of the pass's own, and the
    mixer itself is unchanged."""
    torch.manual_seed(0)
    # A block is 8 clusters. The wrapper takes 320 threads while the blocks fit.
    large = ops.solospec_fused_mamba_max_active_clusters(
        num_heads, 64, 128, 8, 4, block_len, 320
    )
    num_blocks = 1 if threads == 320 else large // 8 + 1
    num_accepted = [1 + (4 + 4 * i) % block_len for i in range(num_blocks)]
    vllm_config = get_current_vllm_config()
    vllm_config.model_config = _bf16_model_config(tmp_path)
    # The kernel reads the scan state in FP32, as vLLM keeps it for Nemotron-H.
    vllm_config.cache_config.mamba_ssm_cache_dtype = "float32"
    monkeypatch.setattr(ssu_dispatch, "_mamba_ssu_backend", None)
    spec = MambaSpec(
        block_size=16,
        shapes=((16, 64),),
        dtypes=(torch.float16,),
        mamba_type=MambaAttentionBackendEnum.MAMBA2,
    )
    groups = [KVCacheGroup.from_layers({"mixer": MambaManager.layer_config(spec)})]
    ssu_dispatch.initialize_mamba_ssu_backend(
        MambaConfig(),
        KVCacheConfig(num_blocks=1, kv_cache_tensors=[], kv_cache_groups=groups),
    )
    with set_default_torch_dtype(torch.bfloat16), torch.device("cuda"):
        mixer = MambaMixer2(
            hidden_size=256,
            ssm_state_size=128,
            conv_kernel_size=4,
            intermediate_size=num_heads * 64,
            use_conv_bias=True,
            use_bias=False,
            n_groups=8,
            num_heads=num_heads,
            head_dim=64,
            model_config=vllm_config.model_config,
            cache_config=vllm_config.cache_config,
            prefix="mixer",
        )
    for parameter in mixer.parameters():
        torch.nn.init.normal_(parameter, std=0.05)
    mixer.A.data.uniform_(-1.0, -0.1)
    mixer.norm.weight.data.add_(1.0)

    # Block 0 is the null block. Each request has a state block for each row,
    # and a free block at the end.
    num_state_blocks = 1 + num_blocks * block_len + num_blocks
    state_len = mixer.conv_kernel_size - 1 + block_len - 1
    conv_shape = (
        (mixer.conv_dim, state_len)
        if is_conv_state_dim_first()
        else (state_len, mixer.conv_dim)
    )
    with torch.device("cuda"):
        mixer.kv_cache = (
            torch.randn(num_state_blocks, *conv_shape, dtype=torch.bfloat16),
            torch.randn(num_state_blocks, num_heads, 64, 128),
        )
        state_indices = 1 + torch.arange(
            num_blocks * block_len, dtype=torch.int32
        ).view(num_blocks, block_len)
        metadata = Mamba2AttentionMetadata(
            num_prefills=0,
            num_prefill_tokens=0,
            num_decodes=num_blocks,
            num_decode_tokens=num_blocks * block_len,
            num_reqs=num_blocks,
            has_initial_states_p=None,
            query_start_loc_p=None,
            state_indices_tensor_p=None,
            state_indices_tensor_d=state_indices,
            query_start_loc_d=block_len
            * torch.arange(num_blocks + 1, dtype=torch.int32),
            num_accepted_tokens=torch.tensor(num_accepted, dtype=torch.int32),
            seq_lens=torch.zeros(num_blocks, dtype=torch.int32),
            # A draft pass stores no state.
            dst_state_indices_tensor_d=torch.zeros_like(state_indices),
        )
        hidden_states = torch.randn(num_blocks * block_len, 256, dtype=torch.bfloat16)
    assert fused_mamba.unsupported_reason(mixer, block_len, ()) is None
    fused = fused_mamba._FusedMixer(mixer, block_len)
    assert fused.max_clusters[320] == large
    if threads == 320 and large < 8:
        # One block of 320 threads does not fit at once (128 heads on a GB200),
        # so the wrapper never takes them there. They still give the output.
        fused.max_clusters[320] = 8

    with set_forward_context({"mixer": metadata}, vllm_config):
        own = mixer(hidden_states)
        # The mixer as the Nemotron-H draft forward runs it (FusedMambaBlock).
        projected_states, _ = mixer.in_proj(hidden_states)
        core = torch.empty(
            hidden_states.shape[0],
            mixer.num_heads * mixer.head_dim,
            dtype=own.dtype,
            device=own.device,
        )
        torch.ops.vllm.solospec_nemotron_h_fused_mamba(
            projected_states, core, fused.name
        )
        got, _ = mixer.out_proj(core)
        again = mixer(hidden_states)

    torch.testing.assert_close(again, own)
    # The mixer's own kernels round to BF16 between the steps.
    error = (got.float() - own.float()).norm() / own.float().norm()
    assert error < 0.02, error

    # A pass that reads the scan state from slots of its own, as a ReplaySSM
    # draft pass does: the free blocks get the committed scan states, which
    # their own blocks no longer hold. Every column of a request names its slot.
    ssm_state = mixer.kv_cache[1]
    rows = torch.arange(num_blocks, device="cuda")
    assert metadata.num_accepted_tokens is not None
    columns = metadata.num_accepted_tokens.long() - 1
    committed = state_indices[rows, columns].long()
    slots = num_state_blocks - num_blocks + rows
    ssm_state[slots] = ssm_state[committed]
    ssm_state[committed] = torch.randn_like(ssm_state[committed])
    from_slots = dataclasses.replace(
        metadata,
        src_state_indices_tensor_d=slots.int()[:, None].expand(-1, block_len),
    )
    states = [state.clone() for state in mixer.kv_cache]
    with set_forward_context({"mixer": from_slots}, vllm_config):
        core = torch.empty_like(core)
        torch.ops.vllm.solospec_nemotron_h_fused_mamba(
            projected_states, core, fused.name
        )
        got_from_slots, _ = mixer.out_proj(core)
    assert torch.equal(got_from_slots, got)
    for state, before in zip(mixer.kv_cache, states):
        assert torch.equal(state, before)
    # A ReplaySSM pass without the slots has no committed scan state.
    monkeypatch.setattr(mixer, "use_replayssm", True)
    with (
        set_forward_context({"mixer": metadata}, vllm_config),
        pytest.raises(RuntimeError, match="src_state_indices_tensor_d"),
    ):
        fused(hidden_states, hidden_states)


NVFP4_W4A16 = dict(quant_method="W4A16_NVFP4", is_checkpoint_nvfp4_serialized=True)


def _fill_nvfp4(module: torch.nn.Module, prefix: str = "") -> dict[str, torch.Tensor]:
    """Gives a module of a ModelOpt NVFP4 checkpoint random checkpoint tensors:
    packed 4-bit weights, FP8 block scales near 1 and one scale of 0.01 for
    each weight. Returns the tensors."""
    weight = getattr(module, f"{prefix}weight")
    weight.data.random_(0, 256)
    scale = getattr(module, f"{prefix}weight_scale")
    scale.data.copy_((torch.rand(scale.shape, device="cuda") + 0.5).to(scale.dtype))
    getattr(module, f"{prefix}weight_scale_2").data.fill_(0.01)
    names = ("weight", "weight_scale", "weight_scale_2")
    return {name: getattr(module, prefix + name).data.clone() for name in names}


def _nvfp4_layer(tensors: dict[str, torch.Tensor] | None = None) -> RowParallelLinear:
    """A linear layer of a ModelOpt NVFP4 checkpoint with BF16 activations, on
    the GPU, with the kernel of the current kernel configuration. Its
    checkpoint tensors are `tensors`, or random ones."""
    quant_config = ModelOptNvFp4Config(**NVFP4_W4A16)
    with set_default_torch_dtype(torch.bfloat16), torch.device("cuda"):
        layer = RowParallelLinear(256, 320, bias=False, quant_config=quant_config)
    if tensors is None:
        tensors = _fill_nvfp4(layer)
    else:
        for name, tensor in tensors.items():
            getattr(layer, name).data.copy_(tensor)
    layer.checkpoint_tensors = tensors
    layer.quant_method.process_weights_after_loading(layer)
    return layer


@needs_sm100
def test_marlin_copy_of_a_flashinfer_nvfp4_weight_has_the_marlin_layout(
    dist_init, tmp_path
):
    """The fused MoE kernels read the shared expert in the Marlin layout. A
    layer with the FlashInfer kernel gives that layout from the checkpoint's
    packing that its kernel keeps: the same bits that Marlin makes from the
    checkpoint."""
    torch.manual_seed(0)
    vllm_config = get_current_vllm_config()
    vllm_config.model_config = _bf16_model_config(tmp_path)
    layer = _nvfp4_layer()
    vllm_config.kernel_config.linear_backend_per_quant = {"nvfp4_w4a16": "marlin"}
    marlin_layer = _nvfp4_layer(layer.checkpoint_tensors)
    own_weight = layer.weight.data.clone()

    draft_layer = fused_moe._marlin_layer(layer)

    assert draft_layer is not layer and draft_layer is not None
    for name in ("weight", "weight_scale", "weight_global_scale"):
        got, expected = getattr(draft_layer, name), getattr(marlin_layer, name)
        # The scale of the whole weight has one element in both, as () or (1,).
        assert got.numel() == expected.numel() and got.dtype == expected.dtype
        if got.numel() > 1:
            assert got.shape == expected.shape
        got, expected = got.reshape(-1), expected.reshape(-1)
        assert torch.equal(got.view(torch.uint8), expected.view(torch.uint8)), name
    # The layer keeps its own weight, and a Marlin layer needs no copy.
    assert torch.equal(layer.weight.data, own_weight)
    assert fused_moe._marlin_layer(marlin_layer) is marlin_layer


# Both variants of the kernels: blocks of at most 8 rows, and of 9 to 16 rows.
@needs_sm100
@pytest.mark.parametrize("block_len", [8, 12])
def test_fused_moe_kernels_give_the_output_of_the_layers_own_path(
    dist_init, workspace_init, tmp_path, block_len
):
    """Inside a draft pass with shared routing, two kernels compute the routed
    experts and the shared expert of a layer that has the shape of the
    kernels, as the layer's own kernels do with the draft routing. The shared
    expert keeps its weights."""
    torch.manual_seed(0)
    num_blocks, num_experts, hidden_size = 2, 8, 2688
    vllm_config = get_current_vllm_config()
    vllm_config.model_config = _bf16_model_config(tmp_path)
    quant_config = ModelOptNvFp4Config(**NVFP4_W4A16)
    with set_default_torch_dtype(torch.bfloat16), torch.device("cuda"):
        shared = NemotronHMLP(
            None,
            hidden_size,
            3712,
            quant_config,
            reduce_results=False,
            prefix="moe.shared_experts",
        )
        layer = FusedMoEFactory(
            shared_experts=shared,
            num_experts=num_experts,
            top_k=6,
            hidden_size=hidden_size,
            intermediate_size=1856,
            renormalize=True,
            quant_config=quant_config,
            ckpt_names=("up_proj", "down_proj", None),
            prefix="moe.experts",
            scoring_func="sigmoid",
            e_score_correction_bias=torch.nn.Parameter(0.1 * torch.randn(num_experts)),
            activation=activation_without_mul("relu2"),
            routed_scaling_factor=2.5,
            routed_scale_mode=RoutedScaleMode.OUTPUT,
        )
    assert isinstance(layer, MoERunner)
    for projection in (shared.up_proj, shared.down_proj):
        _fill_nvfp4(projection)
        projection.quant_method.process_weights_after_loading(projection)
    experts = layer.routed_experts
    for prefix in ("w13_", "w2_"):
        _fill_nvfp4(experts, prefix)
        getattr(experts, f"{prefix}input_scale").data.fill_(1.0)
    experts.quant_method.process_weights_after_loading(experts)
    shared_weight = shared.up_proj.weight.data.clone()
    hidden_states = torch.randn(
        num_blocks * block_len, hidden_size, dtype=torch.bfloat16, device="cuda"
    )
    logits = torch.randn(num_blocks * block_len, num_experts, device="cuda")

    DraftRouting(torch.nn.ModuleList([layer]), block_len, SHARED_OPTIONS).install()
    weights = fused_moe.marlin_weights(layer, 6, block_len, ())
    assert not isinstance(weights, str)
    scratch = fused_moe.FusedMoEScratch(block_len, num_blocks, torch.device("cuda"))
    fused = fused_moe.FusedSharedMoE(layer, block_len, weights, scratch)
    with set_forward_context(None, vllm_config):
        mark_draft_pass()
        # The fused kernels as FusedMoEBlock calls them; the block applies the
        # routed scale and the sum outside the op.
        got_shared, got_routed = torch.ops.vllm.solospec_nemotron_h_fused_moe(
            hidden_states, logits, fused.name
        )
        got = got_shared + 2.5 * got_routed
        # The layer's own kernels with the same draft routing.
        own_shared, own_routed = cast(
            tuple[torch.Tensor, torch.Tensor],
            layer._forward_impl(hidden_states, logits, hidden_states, None),
        )
    own = own_shared + 2.5 * own_routed
    # The kernels hold 6 experts for each block and read the target's weights.
    assert isinstance(fused_moe.marlin_weights(layer, 4, block_len, ()), str)
    adapted = [shared.down_proj]
    assert isinstance(fused_moe.marlin_weights(layer, 6, block_len, adapted), str)

    assert torch.equal(shared.up_proj.weight.data, shared_weight)
    # The layer's own kernels round each expert's output to BF16.
    error = (got.float() - own.float()).norm() / own.float().norm()
    assert error < 0.02, error
