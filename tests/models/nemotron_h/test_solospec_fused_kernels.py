# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The fused draft kernels of the Nemotron-H draft pass (CuTe DSL, SM100, SM120)
against the draft layers' unfused paths."""

import json

import pytest
import torch
from transformers import NemotronHConfig

from tests.models.nemotron_h.test_solospec_mamba import make_layers
from vllm.config import (
    ModelConfig,
    SpeculativeConfig,
    VllmConfig,
    get_current_vllm_config,
    set_current_vllm_config,
)
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4Config
from vllm.models.nemotron_h.common.model import NemotronHMoEDecoderLayer
from vllm.models.nemotron_h.common.solospec_moe import shared_routing_moe
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_cutedsl
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.attention.backends.mamba2_attn import Mamba2AttentionMetadata
from vllm.v1.worker.gpu.spec_decode.solospec.config import SETTINGS_FILE
from vllm.v1.worker.gpu.spec_decode.solospec.routing import SharedRouting

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda()
    or not has_cutedsl()
    or not (
        current_platform.is_device_capability_family(100)
        or current_platform.is_device_capability_family(120)
    ),
    reason="the fused draft kernels need an SM100 or SM120 GPU and CuTe DSL",
)

NVFP4_W4A16 = dict(quant_method="W4A16_NVFP4", is_checkpoint_nvfp4_serialized=True)
# The MoE layer of NVIDIA-Nemotron-3.5-Lightning-30B-A3B and its adapter's
# shared routing.
LIGHTNING_MOE = dict(
    hidden_size=2688,
    n_routed_experts=128,
    num_experts_per_tok=6,
    moe_intermediate_size=1856,
    moe_shared_expert_intermediate_size=3712,
    routed_scaling_factor=2.5,
    hybrid_override_pattern="E",
)
RESERVED = ((1, 2), (0, 2), (2, 1), (3, 1))


def _mamba_mixer(tmp_path, num_heads: int, num_spec: int, num_reqs: int):
    """A Mamba2 mixer of Nemotron-H with `num_heads` heads and random
    weights and states, the metadata of a draft step of `num_reqs` requests
    and its read-only form."""
    vllm_config = get_current_vllm_config()
    # The kernel reads the SSM state in FP32, as Nemotron-H keeps it.
    vllm_config.cache_config.mamba_ssm_cache_dtype = "float32"
    mixer, _, buffers = make_layers(
        tmp_path, None, num_spec, num_reqs, mamba_num_heads=num_heads
    )
    mixer.norm.weight.data.normal_(1.0, 0.1)
    block_len = 1 + num_spec
    metadata = Mamba2AttentionMetadata(
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=num_reqs,
        num_decode_tokens=num_reqs * block_len,
        num_reqs=num_reqs,
        has_initial_states_p=None,
        query_start_loc_p=None,
        state_indices_tensor_p=None,
        state_indices_tensor_d=1
        + torch.arange(num_reqs * block_len, dtype=torch.int32, device="cuda").view(
            num_reqs, block_len
        ),
        query_start_loc_d=block_len
        * torch.arange(num_reqs + 1, dtype=torch.int32, device="cuda"),
        num_accepted_tokens=torch.tensor(
            [1 + (4 + 3 * i) % block_len for i in range(num_reqs)],
            dtype=torch.int32,
            device="cuda",
        ),
        seq_lens=torch.zeros(num_reqs, dtype=torch.int32, device="cuda"),
    )
    return mixer, buffers.read_only(metadata), vllm_config


# The mixers of Nemotron-3.5-Lightning (64 heads, 11 drafts, thread blocks of
# 320 threads) and of Nemotron-3.5-Super (128 heads, 7 drafts, more blocks
# than fit on the GPU at once: thread blocks of 256 threads).
@pytest.mark.parametrize(("num_heads", "num_spec"), [(64, 11), (128, 7)])
@torch.inference_mode()
def test_fused_mamba_core_equals_the_read_only_pass(
    dist_init, tmp_path, num_heads, num_spec
):
    """The fused core of a mixer computes the read-only pass and the gated
    norm in one launch, and stores no state. A GPU that holds no cluster of a
    group's heads refuses the kernel."""
    from vllm.models.nemotron_h.nvidia.solospec_fused_mamba import (
        FusedMambaCore,
        max_active_clusters,
        unsupported_reason,
    )

    if num_heads == 128 and max_active_clusters(16, 0) == 0:
        # A GPU without a cluster of 16 blocks (SM120) keeps the stock pass.
        mixer, _, _ = _mamba_mixer(tmp_path, num_heads, num_spec, 1)
        reason = unsupported_reason(mixer, 1 + num_spec)
        assert reason == "the GPU holds no cluster of the heads of a group"
        return
    num_reqs = 1 if num_heads == 64 else max_active_clusters(16, 0) // 8 + 1
    mixer, read_only, vllm_config = _mamba_mixer(
        tmp_path, num_heads, num_spec, num_reqs
    )
    assert unsupported_reason(mixer, 1 + num_spec) is None
    core = FusedMambaCore(mixer, 1 + num_spec, vllm_config)
    size = mixer.tped_intermediate_size + mixer.tped_conv_size + mixer.tped_dt_size
    projected_states = torch.randn(
        read_only.num_decode_tokens, size, dtype=torch.bfloat16, device="cuda"
    )
    before = [state.clone() for state in mixer.kv_cache]

    with set_forward_context({mixer.prefix: read_only}, vllm_config):
        expected = torch.zeros_like(projected_states[:, : mixer.tped_intermediate_size])
        # The stock conv writes its output over its input.
        mixer.conv_ssm_forward(projected_states.clone(), expected)
        gate = projected_states[:, : mixer.tped_intermediate_size]
        expected = mixer.norm(expected, gate)
        output = torch.empty_like(expected)
        torch.ops.vllm.solospec_nemotron_h_fused_mamba(
            projected_states, output, core.name
        )

    for old, new in zip(before, mixer.kv_cache):
        assert torch.equal(new, old)
    # The stock kernels round to BF16 between the steps.
    error = (output.float() - expected.float()).norm() / expected.float().norm()
    assert error < 0.02, error


def _fill_nvfp4(module: torch.nn.Module, prefix: str = "") -> dict[str, torch.Tensor]:
    """Gives a module of a ModelOpt NVFP4 checkpoint random checkpoint tensors:
    packed 4-bit weights, FP8 block scales near 1 and one scale of 0.01 for
    each weight. Returns the tensors."""
    getattr(module, f"{prefix}weight").data.random_(0, 256)
    scale = getattr(module, f"{prefix}weight_scale")
    scale.data.copy_((torch.rand(scale.shape, device="cuda") + 0.5).to(scale.dtype))
    getattr(module, f"{prefix}weight_scale_2").data.fill_(0.01)
    names = ("weight", "weight_scale", "weight_scale_2")
    return {name: getattr(module, prefix + name).data.clone() for name in names}


# Both variants of the kernels: blocks of at most 8 rows, and of 9 to 16 rows.
@pytest.mark.skipif(
    not current_platform.is_device_capability_family(100),
    reason="the fused MoE kernels run on SM100 GPUs",
)
@pytest.mark.parametrize("num_spec", [7, 11])
@torch.inference_mode()
def test_fused_moe_kernels_equal_the_draft_moe_path(
    dist_init, workspace_init, tmp_path, num_spec
):
    """With shared routing, two launches compute the routed experts and the
    shared expert of a NVFP4 MoE layer of Nemotron-3.5-Lightning, as the
    layer's own kernels do with the same routing."""
    from vllm.models.nemotron_h.nvidia.solospec_fused_moe import FusedMoEDraft

    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / SETTINGS_FILE).write_text(
        json.dumps({"mask_token_id": 0, "moe_routing": "shared"})
    )
    NemotronHConfig(**LIGHTNING_MOE).save_pretrained(tmp_path)
    vllm_config = VllmConfig(
        model_config=ModelConfig(model=str(tmp_path), dtype="bfloat16")
    )
    vllm_config.speculative_config = SpeculativeConfig(
        method="solospec",
        num_speculative_tokens=num_spec,
        speculator_options={"adapter_path": str(adapter)},
    )
    with (
        set_current_vllm_config(vllm_config),
        set_default_torch_dtype(torch.bfloat16),
        torch.device("cuda"),
    ):
        layer = NemotronHMoEDecoderLayer(
            vllm_config.model_config.hf_config,
            layer_idx=0,
            quant_config=ModelOptNvFp4Config(**NVFP4_W4A16),
            parallel_config=vllm_config.parallel_config,
            prefix="model.layers.0",
        )
    torch.manual_seed(0)
    mixer = layer.mixer
    mixer.gate.weight.data.normal_(std=0.02)
    mixer.gate.e_score_correction_bias.data.normal_(50.0, 0.1)
    shared = mixer.shared_experts
    assert shared is not None
    for projection in (shared.up_proj, shared.down_proj):
        _fill_nvfp4(projection)
        projection.quant_method.process_weights_after_loading(projection)
    experts = mixer.experts.routed_experts
    for prefix in ("w13_", "w2_"):
        _fill_nvfp4(experts, prefix)
        getattr(experts, f"{prefix}input_scale").data.fill_(1.0)
    experts.quant_method.process_weights_after_loading(experts)
    block_len, num_blocks = 1 + num_spec, 3
    routing = SharedRouting(
        block_len, torch.device("cuda"), reserved=RESERVED, weight_power=0.8
    )
    own = shared_routing_moe(mixer, routing, vllm_config)
    fused = shared_routing_moe(
        mixer, routing, vllm_config, FusedMoEDraft(block_len, num_blocks)
    )
    assert own is not None and own.fused is None
    assert fused is not None and fused.fused is not None
    hidden_states = torch.randn(
        num_blocks * block_len, 2688, dtype=torch.bfloat16, device="cuda"
    )
    logits = torch.randn(num_blocks * block_len, 128, device="cuda")

    def relative_error() -> float:
        """The fused kernels' output against the layer's own kernels'."""
        with set_forward_context(None, vllm_config):
            got_shared, got_routed = fused(hidden_states, hidden_states, logits)
            own_shared, own_routed = own(hidden_states, hidden_states, logits)
        got = (got_shared + 2.5 * got_routed).float()
        expected = (own_shared + 2.5 * own_routed).float()
        return ((got - expected).norm() / expected.norm()).item()

    # The layer's own kernels round each expert's output to BF16.
    assert relative_error() < 0.02
    # A weight reload replaces the shared expert's weight in place; the
    # target's reload hook repacks the kernels' copy.
    shared.up_proj.weight.data.random_(0, 256)
    fused.refresh()
    assert relative_error() < 0.02
