# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the Qwen4 MoE megakernel backend (`--moe-backend qwen4_mega_moe`).

The single-process tests pin the backend's wiring: a self-dispatching NVFP4
backend that refuses deployments outside the Qwen3.8-Flash-Next routed-expert
geometry on 2, 4 or 8 EP ranks, and that `--moe-backend auto` selects for a
Qwen4Exp target on DEP2/4/8 (data and expert parallel, TP = PP = 1) only.

The 4-GPU tests build two ModelOpt NVFP4 MoE layers on DEP4, load random
experts through the layer's weight loader and the NVFP4 oracle, and compare
their outputs with the single-GPU FlashInfer CuTeDSL MoE (the
`FLASHINFER_CUTEDSL` backend's kernel) over the same kernel-format weights of
all 512 experts, gathered from the ranks. Their bodies take the EP size from
the process group.
"""

import copy
import json

import pytest
import regex as re
import torch
from transformers import Qwen3MoeConfig, Qwen4ExpConfig, Qwen4ExpTextConfig

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from tests.distributed.eplb_utils import distributed_run, set_env_vars_and_device
from vllm import _custom_ops as ops
from vllm.config import (
    KernelConfig,
    LoadConfig,
    LoRAConfig,
    ModelConfig,
    ParallelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.config.kernel import (
    MEGA_MOE_BACKENDS,
    PASSTHROUGH_ALL2ALL_BACKEND,
    QWEN4_MEGA_MOE,
    SELF_DISPATCHING_MOE_BACKENDS,
    bind_passthrough_all2all_backend,
)
from vllm.config.utils import replace
from vllm.distributed.parallel_state import (
    ensure_model_parallel_initialized,
    get_ep_group,
)
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.layer import FusedMoEFactory, MoERunner
from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import (
    NvFp4MoeBackend,
    backend_to_kernel_cls,
    is_global_sf_supported_for_nvfp4_backend,
    map_nvfp4_backend,
    select_nvfp4_moe_backend,
)
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import fused_topk
from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4Config
from vllm.model_executor.layers.quantization.utils.flashinfer_fp4_moe import (
    nvfp4_swizzled_scale_to_cutedsl_mma_view,
)
from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
    activation_to_flashinfer_int,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kNvfp4Dynamic,
    kNvfp4DynamicToken,
    kNvfp4Static,
)
from vllm.models.qwen4_exp.nvidia.moe.adapter import (
    qwen4_mega_moe_unsupported_reasons,
)
from vllm.models.qwen4_exp.nvidia.moe.deployment import (
    maybe_select_qwen4_mega_moe,
    qwen4_mega_moe_deployment_unsupported_reasons,
    validate_qwen4_mega_moe_deployment,
)
from vllm.models.qwen4_exp.nvidia.moe.experts import Qwen4MegaMoEExperts
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.utils.flashinfer import flashinfer_cute_dsl_fused_moe_nvfp4
from vllm.utils.network_utils import get_open_port
from vllm.v1.worker.workspace import init_workspace_manager

HIDDEN, INTER, NUM_EXPERTS, TOP_K, EP_SIZE = 2560, 640, 512, 10, 4
CAPACITY = 512
# Tokens per rank of two steps (ranks 0-7): the first runs the large-batch
# tactics, the second the small-batch ones. Ranks differ, as DP ranks do.
STEPS = ((300, 1, 37, 128, 5, 64, 1, 200), (1, 3, 2, 1, 1, 2, 4, 2))
# The megakernel and the reference share weights and activation quantization;
# they differ in accumulation order and bf16 rounding of partial sums (~5e-3).
MAX_REL_L2 = 1e-2

requires_sm100 = pytest.mark.skipif(
    not current_platform.is_device_capability_family(100),
    reason="The Qwen4 MoE megakernel requires SM100",
)


def _moe_config(
    ep_size: int = EP_SIZE,
    all2all_backend: str = PASSTHROUGH_ALL2ALL_BACKEND,
    **overrides,
) -> FusedMoEConfig:
    parallel = FusedMoEParallelConfig(
        tp_size=1,
        tp_rank=0,
        pcp_size=1,
        pcp_rank=0,
        dp_size=ep_size,
        dp_rank=0,
        ep_size=ep_size,
        ep_rank=0,
        sp_size=1,
        use_ep=True,
        all2all_backend=all2all_backend,
        enable_eplb=False,
    )
    num_experts = overrides.pop("num_experts", NUM_EXPERTS)
    kwargs = dict(
        num_experts=num_experts,
        experts_per_token=TOP_K,
        hidden_dim=HIDDEN,
        intermediate_size=INTER,
        num_local_experts=num_experts // ep_size,
        num_logical_experts=num_experts,
        activation=MoEActivation.SILU,
        device="cuda",
        routing_method=RoutingMethodType.Renormalize,
        moe_parallel_config=parallel,
        in_dtype=torch.bfloat16,
        moe_backend=QWEN4_MEGA_MOE,
        max_num_tokens=CAPACITY,
    )
    kwargs.update(overrides)
    return FusedMoEConfig(**kwargs)


def test_backend_dispatches_and_combines_itself():
    """The framework binds the pass-through all2all, as for the FlashInfer
    MoE-EP megakernels, and LoRA is refused like for any megakernel."""
    assert QWEN4_MEGA_MOE in SELF_DISPATCHING_MOE_BACKENDS
    assert QWEN4_MEGA_MOE in MEGA_MOE_BACKENDS

    parallel = ParallelConfig()
    bind_passthrough_all2all_backend(QWEN4_MEGA_MOE, parallel)
    assert parallel.all2all_backend == PASSTHROUGH_ALL2ALL_BACKEND
    with pytest.raises(ValueError, match="cannot be paired"):
        bind_passthrough_all2all_backend(
            QWEN4_MEGA_MOE, ParallelConfig(all2all_backend="deepep_low_latency")
        )

    with pytest.raises(ValueError, match="LoRA is not supported"):
        LoRAConfig().verify_with_kernel_config(KernelConfig(moe_backend=QWEN4_MEGA_MOE))


def test_nvfp4_oracle_maps_the_backend_to_its_experts():
    backend = map_nvfp4_backend(QWEN4_MEGA_MOE)
    assert backend is NvFp4MoeBackend.QWEN4_MEGA_MOE
    assert backend_to_kernel_cls(backend) == [Qwen4MegaMoEExperts]
    # Tokens are quantized on their own rank and dequantized on the expert
    # rank, so every rank must load the input scales of all experts.
    assert is_global_sf_supported_for_nvfp4_backend(backend)


@pytest.mark.usefixtures("default_vllm_config")
def test_explicit_backend_refuses_a_swiglu_clamp():
    with pytest.raises(ValueError, match="does not apply the SwiGLU clamp"):
        select_nvfp4_moe_backend(
            _moe_config(swiglu_limit=7.0), kNvfp4Static, kNvfp4Dynamic
        )


@pytest.mark.usefixtures("default_vllm_config")
@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({}, None),
        ({"hidden_dim": 4096}, "hidden size 4096 (needs 2560)"),
        ({"intermediate_size": 512}, "intermediate size 512 (needs 640)"),
        ({"num_experts": 256}, "256 experts (needs 512)"),
        ({"experts_per_token": 8}, "top-8 routing (needs top-10)"),
        ({"ep_size": 3}, "expert parallel size 3 (needs 2, 4 or 8)"),
        (
            {"all2all_backend": "allgather_reducescatter"},
            "all2all backend allgather_reducescatter",
        ),
        ({"in_dtype": torch.float16}, "activation dtype torch.float16"),
        ({"has_bias": True}, "expert bias"),
        ({"swiglu_limit": 7.0}, "SwiGLU clamp"),
    ],
)
def test_unsupported_reasons_name_the_violated_constraint(overrides, reason):
    """The kernel is specialized for Qwen3.8-Flash-Next NVFP4 on EP4."""
    reasons = qwen4_mega_moe_unsupported_reasons(_moe_config(**overrides))
    assert reasons == (() if reason is None else (reason,))


@requires_sm100
@pytest.mark.usefixtures("default_vllm_config")
def test_is_supported_config_on_blackwell():
    def is_supported(moe, activation_key=kNvfp4Dynamic):
        return Qwen4MegaMoEExperts.is_supported_config(
            Qwen4MegaMoEExperts,
            moe,
            kNvfp4Static,
            activation_key,
            mk.FusedMoEActivationFormat.Standard,
        )

    assert is_supported(_moe_config()) == (True, None)
    supported, reason = is_supported(_moe_config(), kNvfp4DynamicToken)
    assert not supported and "quantization scheme" in reason
    supported, reason = is_supported(_moe_config(hidden_dim=4096))
    assert not supported and "hidden size 4096" in reason


@requires_sm100
@pytest.mark.usefixtures("default_vllm_config")
def test_oracle_auto_never_selects_the_megakernel():
    """Only config resolution turns `auto` into qwen4_mega_moe, where the
    pass-through all2all and the MTP draft's backend are settled as well."""
    backend, _ = select_nvfp4_moe_backend(
        _moe_config(moe_backend="auto", all2all_backend="allgather_reducescatter"),
        kNvfp4Static,
        kNvfp4Dynamic,
    )
    assert backend is not NvFp4MoeBackend.QWEN4_MEGA_MOE


def _write_checkpoint(path, config, experts_prefix: str) -> str:
    """A config-only ModelOpt MIXED_PRECISION checkpoint like
    nvidia/Qwen3.8-Flash-Next-NVFP4: NVFP4 routed experts, an FP8 MTP head."""
    config.save_pretrained(path)
    with open(path / "config.json") as f:
        hf_config = json.load(f)
    hf_config["quantization_config"] = {
        "quant_method": "modelopt",
        "quant_algo": "MIXED_PRECISION",
        "quantized_layers": {
            **{
                f"{experts_prefix}.{i}.mlp.experts": {
                    "quant_algo": "NVFP4",
                    "group_size": 16,
                }
                for i in range(2)
            },
            "mtp.layers.0.mlp.experts": {
                "quant_algo": "FP8_BLOCK_SCALES",
                "group_size": 128,
            },
        },
    }
    with open(path / "config.json", "w") as f:
        json.dump(hf_config, f)
    return str(path)


_GEOMETRY = dict(
    hidden_size=HIDDEN,
    moe_intermediate_size=INTER,
    num_experts=NUM_EXPERTS,
    num_experts_per_tok=TOP_K,
    vocab_size=64,
    intermediate_size=32,
    num_hidden_layers=2,
    num_attention_heads=2,
    num_key_value_heads=1,
    head_dim=8,
    dtype="bfloat16",
)


@pytest.fixture(scope="module")
def qwen4_model_config(tmp_path_factory) -> ModelConfig:
    """Qwen3.8-Flash-Next NVFP4's MoE geometry, otherwise tiny."""
    text_config = Qwen4ExpTextConfig(
        **_GEOMETRY,
        shared_expert_intermediate_size=INTER,
        layer_types=["linear_attention", "full_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        eos_token_id=1,
        hc_count=2,
        hc_lowrank=4,
        ple_layer_ids=[],
        mtp_num_hidden_layers=1,
        mtp={"hybrid": True},
    )
    config = Qwen4ExpConfig(
        architectures=["Qwen4ExpForConditionalGeneration"], text_config=text_config
    )
    path = tmp_path_factory.mktemp("qwen4_exp_nvfp4")
    model = _write_checkpoint(path, config, "model.language_model.layers")
    return ModelConfig(model=model, skip_tokenizer_init=True)


@pytest.fixture(scope="module")
def other_model_config(tmp_path_factory) -> ModelConfig:
    """Another MoE architecture with the same geometry and quantization."""
    config = Qwen3MoeConfig(architectures=["Qwen3MoeForCausalLM"], **_GEOMETRY)
    path = tmp_path_factory.mktemp("qwen3_moe_nvfp4")
    model = _write_checkpoint(path, config, "model.layers")
    return ModelConfig(model=model, skip_tokenizer_init=True)


def _deployment(
    model_config: ModelConfig, moe_backend: str = "auto", lora: bool = False, **parallel
) -> VllmConfig:
    """The deployment's configs, not yet resolved against the model."""
    parallel = {
        "enable_expert_parallel": True,
        # no executor runs: skip the check of the world size against local GPUs
        "distributed_executor_backend": "mp",
        **parallel,
    }
    vllm_config = VllmConfig(
        parallel_config=ParallelConfig(**parallel),
        kernel_config=KernelConfig(moe_backend=moe_backend),
    )
    vllm_config.model_config = model_config
    vllm_config.lora_config = LoRAConfig() if lora else None
    return vllm_config


_BLACKWELL = DeviceCapability(10, 0)


@pytest.mark.parametrize(
    ("deployment", "reasons"),
    [
        ({"data_parallel_size": 1}, ["data parallel size 1 (needs 2, 4 or 8)"]),
        ({"data_parallel_size": 2}, []),
        ({"data_parallel_size": 3}, ["data parallel size 3 (needs 2, 4 or 8)"]),
        ({"data_parallel_size": 4}, []),
        ({"data_parallel_size": 8}, []),
        ({"data_parallel_size": 16}, ["data parallel size 16 (needs 2, 4 or 8)"]),
        (
            {"data_parallel_size": 4, "tensor_parallel_size": 2},
            ["tensor parallel size 2 (needs 1)"],
        ),
        (
            {"tensor_parallel_size": 4},
            [
                "data parallel size 1 (needs 2, 4 or 8)",
                "tensor parallel size 4 (needs 1)",
            ],
        ),
        (
            {"data_parallel_size": 4, "enable_expert_parallel": False},
            ["expert parallelism off (needs --enable-expert-parallel)"],
        ),
        (
            {"data_parallel_size": 4, "pipeline_parallel_size": 2},
            ["pipeline parallel size 2 (needs 1)"],
        ),
        (
            {"data_parallel_size": 4, "all2all_backend": "deepep_low_latency"},
            ["all2all backend deepep_low_latency"],
        ),
        (
            {
                "data_parallel_size": 4,
                "all2all_backend": "deepep_low_latency",
                "enable_dbo": True,
            },
            ["all2all backend deepep_low_latency", "dual batch overlap"],
        ),
        ({"data_parallel_size": 4, "lora": True}, ["LoRA"]),
    ],
)
def test_deployment_requirements(qwen4_model_config, deployment, reasons):
    """`auto` picks the megakernel exactly where nothing is in the list."""
    vllm_config = _deployment(qwen4_model_config, **deployment)
    assert (
        qwen4_mega_moe_deployment_unsupported_reasons(vllm_config, _BLACKWELL)
        == reasons
    )


def test_deployment_requires_blackwell(qwen4_model_config):
    vllm_config = _deployment(qwen4_model_config, data_parallel_size=4)
    assert qwen4_mega_moe_deployment_unsupported_reasons(
        vllm_config, DeviceCapability(9, 0)
    ) == ["device capability 9.0 (needs SM100 or SM103)"]


def test_auto_keeps_the_default_for_other_models(other_model_config):
    vllm_config = _deployment(other_model_config, data_parallel_size=4)
    assert qwen4_mega_moe_deployment_unsupported_reasons(vllm_config, _BLACKWELL) == [
        (
            "model architecture ['Qwen3MoeForCausalLM'] (needs one of "
            "['Qwen4ExpForCausalLM', 'Qwen4ExpForConditionalGeneration'])"
        )
    ]
    maybe_select_qwen4_mega_moe(vllm_config)
    assert vllm_config.kernel_config.moe_backend == "auto"


def test_explicit_backend_is_respected(qwen4_model_config):
    """Any explicit --moe-backend opts out of the automatic choice."""
    vllm_config = _deployment(
        qwen4_model_config, "flashinfer_cutedsl", data_parallel_size=4
    )
    maybe_select_qwen4_mega_moe(vllm_config)
    assert vllm_config.kernel_config.moe_backend == "flashinfer_cutedsl"


def test_explicit_megakernel_names_every_unmet_requirement(qwen4_model_config):
    vllm_config = _deployment(
        qwen4_model_config, QWEN4_MEGA_MOE, data_parallel_size=3, tensor_parallel_size=2
    )
    reasons = qwen4_mega_moe_deployment_unsupported_reasons(
        vllm_config, current_platform.get_device_capability()
    )
    assert reasons[:2] == [
        "data parallel size 3 (needs 2, 4 or 8)",
        "tensor parallel size 2 (needs 1)",
    ]
    with pytest.raises(ValueError, match=re.escape("; ".join(reasons))):
        validate_qwen4_mega_moe_deployment(vllm_config)


def _resolved(model_config: ModelConfig, moe_backend: str, **parallel) -> VllmConfig:
    return VllmConfig(
        model_config=copy.deepcopy(model_config),
        load_config=LoadConfig(load_format="dummy"),
        parallel_config=ParallelConfig(enable_expert_parallel=True, **parallel),
        kernel_config=KernelConfig(moe_backend=moe_backend),
    )


@requires_sm100
def test_auto_resolves_to_the_explicit_config(qwen4_model_config):
    """On DEP4 `auto` yields the config of an explicit qwen4_mega_moe; when
    the MTP draft rebuilds it with `auto` (as
    `SpeculativeConfig.apply_draft_overrides` does), the draft keeps the
    regular backend and all2all."""
    for moe_backend in ("auto", QWEN4_MEGA_MOE):
        vllm_config = _resolved(qwen4_model_config, moe_backend, data_parallel_size=4)
        assert vllm_config.kernel_config.moe_backend == QWEN4_MEGA_MOE
        assert vllm_config.parallel_config.all2all_backend == (
            PASSTHROUGH_ALL2ALL_BACKEND
        )

    parallel_config = copy.copy(vllm_config.parallel_config)
    parallel_config.all2all_backend = "allgather_reducescatter"
    draft = replace(
        vllm_config,
        kernel_config=replace(vllm_config.kernel_config, moe_backend="auto"),
        parallel_config=parallel_config,
    )
    assert draft.kernel_config.moe_backend == "auto"
    assert draft.parallel_config.all2all_backend == "allgather_reducescatter"


@requires_sm100
def test_auto_keeps_the_default_on_unsupported_deployments(qwen4_model_config):
    vllm_config = _resolved(qwen4_model_config, "auto", data_parallel_size=3)
    assert vllm_config.kernel_config.moe_backend == "auto"
    assert vllm_config.parallel_config.all2all_backend != PASSTHROUGH_ALL2ALL_BACKEND
    with pytest.raises(ValueError, match=re.escape("data parallel size 3")):
        _resolved(qwen4_model_config, QWEN4_MEGA_MOE, data_parallel_size=3)


def _quantize(weight: torch.Tensor):
    """ModelOpt NVFP4: E2M1 codes, linear E4M3 block scales, `weight_scale_2`."""
    global_scale = (448.0 * 6.0 / weight.abs().max().float()).reshape(1)
    codes, block_scales = ops.scaled_fp4_quant(
        weight, global_scale, is_sf_swizzled_layout=False
    )
    return codes, block_scales, (1.0 / global_scale).reshape(())


def _load_random_experts(layer: MoERunner, seed: int) -> None:
    """Load a ModelOpt NVFP4 checkpoint of random experts like the model
    loader does: through the weight loader, one expert and shard at a time."""
    experts = layer.routed_experts
    device = experts.w13_weight.device
    ep_rank = experts.moe_config.moe_parallel_config.ep_rank
    local_experts = experts.moe_config.num_local_experts
    # The scales differ per expert, so the ranks agree on the activation
    # quantization only if each one reduces over the scales of all experts.
    ramp = 2.0 - torch.arange(NUM_EXPERTS, device=device) / NUM_EXPERTS
    a13_scales, a2_scales = 1e-3 * ramp, 1e-2 * ramp

    for expert in range(NUM_EXPERTS):

        def load(name: str, weight: torch.Tensor, shard: str, expert=expert) -> None:
            param = getattr(experts, name)
            experts.weight_loader(param, weight, name, shard, expert, False)

        for shard in ("w1", "w3"):
            load("w13_input_scale", a13_scales[expert], shard)
        load("w2_input_scale", a2_scales[expert], "w2")
        if expert // local_experts != ep_rank:
            continue

        generator = torch.Generator(device=device).manual_seed(seed + expert)
        w13 = 0.05 * torch.randn(2 * INTER, HIDDEN, generator=generator, device=device)
        w2 = 0.05 * torch.randn(HIDDEN, INTER, generator=generator, device=device)
        w13_q, w13_s, w13_s2 = _quantize(w13.bfloat16())
        w2_q, w2_s, w2_s2 = _quantize(w2.bfloat16())
        # ModelOpt stores w13 as [gate (w1); up (w3)].
        for shard, rows in (("w1", slice(0, INTER)), ("w3", slice(INTER, None))):
            load("w13_weight", w13_q[rows], shard)
            load("w13_weight_scale", w13_s[rows], shard)
            load("w13_weight_scale_2", w13_s2, shard)
        load("w2_weight", w2_q, "w2")
        load("w2_weight_scale", w2_s, "w2")
        load("w2_weight_scale_2", w2_s2, "w2")


def _make_layer(index: int, device: torch.device) -> MoERunner:
    with torch.device(device):
        layer = FusedMoEFactory(
            num_experts=NUM_EXPERTS,
            top_k=TOP_K,
            hidden_size=HIDDEN,
            intermediate_size=INTER,
            params_dtype=torch.bfloat16,
            renormalize=True,
            quant_config=ModelOptNvFp4Config(
                is_checkpoint_nvfp4_serialized=True,
                kv_cache_quant_algo=None,
                exclude_modules=[],
            ),
            prefix=f"model.layers.{index}.mlp.experts",
        )
    _load_random_experts(layer, seed=1000 * index)
    layer.routed_experts.quant_method.process_weights_after_loading(
        layer.routed_experts
    )
    return layer


def _gather_experts(tensor: torch.Tensor) -> torch.Tensor:
    raw = tensor.view(torch.uint8) if tensor.element_size() == 1 else tensor
    ep_group = get_ep_group()
    gathered = raw.new_empty((ep_group.world_size * raw.shape[0], *raw.shape[1:]))
    torch.distributed.all_gather_into_tensor(
        gathered, raw.contiguous(), group=ep_group.device_group
    )
    return gathered.view(tensor.dtype)


def _make_reference(layer: MoERunner):
    """The single-GPU FlashInfer CuTeDSL MoE over all 512 kernel-format experts."""
    experts = layer.routed_experts
    quant_config = experts.quant_method.moe_quant_config
    assert quant_config is not None
    assert quant_config.a1_gscale is not None and quant_config.a2_gscale is not None
    w13 = _gather_experts(experts.w13_weight)
    w13_sf = nvfp4_swizzled_scale_to_cutedsl_mma_view(
        _gather_experts(experts.w13_weight_scale)
    )
    w2 = _gather_experts(experts.w2_weight)
    w2_sf = nvfp4_swizzled_scale_to_cutedsl_mma_view(
        _gather_experts(experts.w2_weight_scale)
    )
    fc1_alpha = _gather_experts(quant_config.g1_alphas)
    fc2_alpha = _gather_experts(quant_config.g2_alphas)
    a1_gscale = quant_config.a1_gscale[:1]
    a2_gscale = quant_config.a2_gscale[:1]

    def reference(hidden_states, topk_ids, topk_weights):
        x, x_sf = ops.scaled_fp4_quant(
            hidden_states, a1_gscale, is_sf_swizzled_layout=False
        )
        output = torch.empty_like(hidden_states)
        flashinfer_cute_dsl_fused_moe_nvfp4(
            x=x,
            x_sf=x_sf.unsqueeze(-1),
            token_selected_experts=topk_ids,
            token_final_scales=topk_weights,
            w1_weight=w13,
            w1_weight_sf=w13_sf,
            w1_alpha=fc1_alpha,
            fc2_input_scale=a2_gscale,
            w2_weight=w2,
            w2_weight_sf=w2_sf,
            w2_alpha=fc2_alpha,
            num_experts=NUM_EXPERTS,
            top_k=TOP_K,
            num_local_experts=NUM_EXPERTS,
            local_expert_offset=0,
            output_dtype=torch.bfloat16,
            moe_output=output,
            activation_type=activation_to_flashinfer_int(MoEActivation.SILU),
        )
        return output

    return reference


def _rel_l2(output: torch.Tensor, expected: torch.Tensor) -> float:
    expected = expected.float()
    return ((output.float() - expected).norm() / expected.norm()).item()


def _route(hidden_states, router_logits):
    topk_weights, topk_ids, _ = fused_topk(
        hidden_states, router_logits, TOP_K, renormalize=True
    )
    return topk_ids, topk_weights


def _layers_match_reference(env: dict[str, str], world_size: int, port: int):
    set_env_vars_and_device({**env, "MASTER_PORT": str(port)})
    vllm_config = VllmConfig()
    vllm_config.parallel_config.data_parallel_size = world_size
    vllm_config.parallel_config.enable_expert_parallel = True
    vllm_config.kernel_config.moe_backend = QWEN4_MEGA_MOE
    vllm_config.scheduler_config.max_num_batched_tokens = CAPACITY
    bind_passthrough_all2all_backend(QWEN4_MEGA_MOE, vllm_config.parallel_config)

    with set_current_vllm_config(vllm_config):
        ensure_model_parallel_initialized(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )
        rank = torch.distributed.get_rank()
        vllm_config.parallel_config.data_parallel_rank = rank
        device = torch.device("cuda", torch.accelerator.current_device_index())
        init_workspace_manager(device)
        layers = [_make_layer(index, device) for index in range(2)]
        references = [_make_reference(layer) for layer in layers]
        mega_moe = []
        for layer in layers:
            moe_kernel = layer.routed_experts.quant_method.moe_kernel
            assert moe_kernel is not None
            experts = moe_kernel.fused_experts
            assert isinstance(experts, Qwen4MegaMoEExperts)
            assert experts.mega_moe is not None
            mega_moe.append(experts.mega_moe)
        assert mega_moe[0].workspace is mega_moe[1].workspace

        generator = torch.Generator(device=device).manual_seed(rank)
        inputs = []
        for step in (step[:world_size] for step in STEPS):
            hidden_states = 0.5 * torch.randn(
                step[rank], HIDDEN, generator=generator, device=device
            )
            router_logits = torch.randn(
                step[rank], NUM_EXPERTS, generator=generator, device=device
            )
            inputs.append((step, hidden_states.bfloat16(), router_logits.bfloat16()))

        expected = {}
        for index, (layer, reference) in enumerate(zip(layers, references)):
            for step_index, (step, hidden_states, router_logits) in enumerate(inputs):
                expected[index, step_index] = reference(
                    hidden_states, *_route(hidden_states, router_logits)
                )
                with set_forward_context(
                    None,
                    vllm_config,
                    num_tokens=step[rank],
                    num_tokens_across_dp=torch.tensor(step, dtype=torch.int32),
                ):
                    output = layer(hidden_states, router_logits)
                torch.accelerator.synchronize()
                rel_l2 = _rel_l2(output, expected[index, step_index])
                assert rel_l2 < MAX_REL_L2, (
                    f"rank {rank}, layer {index}, tokens {step}: rel-L2 {rel_l2}"
                )

        # A captured step replays on new inputs.
        step, hidden_states, router_logits = inputs[1]
        topk_ids, topk_weights = _route(hidden_states, router_logits)
        output = torch.empty_like(hidden_states)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            mega_moe[0](
                hidden_states, topk_ids, topk_weights, output, num_tokens_hint=max(step)
            )
        hidden_states.copy_(torch.randn_like(hidden_states))
        new_topk_ids, new_topk_weights = _route(hidden_states, router_logits.flip(-1))
        topk_ids.copy_(new_topk_ids)
        topk_weights.copy_(new_topk_weights)
        graph.replay()
        torch.accelerator.synchronize()
        rel_l2 = _rel_l2(output, references[0](hidden_states, topk_ids, topk_weights))
        assert rel_l2 < MAX_REL_L2, f"rank {rank}, CUDA graph replay: rel-L2 {rel_l2}"

        # EPLB rearranges experts in place through the layer parameters: swap
        # local slots 0 and 1 on every rank and route through the new slots.
        for weight in layers[0].get_expert_weights():
            first = weight[0].clone()
            weight[0].copy_(weight[1])
            weight[1].copy_(first)
        torch.distributed.barrier()
        local_experts = NUM_EXPERTS // world_size
        physical_to_logical = torch.arange(NUM_EXPERTS, device=device)
        physical_to_logical[0::local_experts] += 1
        physical_to_logical[1::local_experts] -= 1
        step, hidden_states, router_logits = inputs[0]
        with set_forward_context(
            None,
            vllm_config,
            num_tokens=step[rank],
            num_tokens_across_dp=torch.tensor(step, dtype=torch.int32),
        ):
            output = layers[0](hidden_states, router_logits[:, physical_to_logical])
        torch.accelerator.synchronize()
        rel_l2 = _rel_l2(output, expected[0, 0])
        assert rel_l2 < MAX_REL_L2, f"rank {rank}, after EPLB swap: rel-L2 {rel_l2}"


def _streaming_dispatch_matches_reference(
    env: dict[str, str], world_size: int, port: int
):
    streaming = {
        "Q4MOE_STREAM_MIN": "0",
        "Q4MOE_SMALL_DISPATCH": "0",
        "Q4MOE_TINY_SORT": "0",
    }
    _layers_match_reference({**env, **streaming}, world_size, port)


@requires_sm100
def test_dep4_layers_match_flashinfer_cutedsl_reference():
    """Two layers share one workspace; eager steps with different token counts
    per rank, a CUDA graph replay and an EPLB expert swap all match the
    single-GPU reference."""
    if torch.accelerator.device_count() < EP_SIZE:
        pytest.skip(f"Need at least {EP_SIZE} GPUs")
    distributed_run(_layers_match_reference, EP_SIZE, get_open_port())


@requires_sm100
def test_dep4_streaming_dispatch_matches_flashinfer_cutedsl_reference():
    """Same steps with every call on the streaming dispatch (token rows sent
    beside FC1, whose tiles wait for their expert group): FC1 must never read
    a row before it has landed."""
    if torch.accelerator.device_count() < EP_SIZE:
        pytest.skip(f"Need at least {EP_SIZE} GPUs")
    distributed_run(_streaming_dispatch_matches_reference, EP_SIZE, get_open_port())
