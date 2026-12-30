# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the Qwen4 MoE megakernel backend (`--moe-backend qwen4_mega_moe`).

The single-process tests pin the backend's wiring: a self-dispatching NVFP4
backend that refuses deployments outside the Qwen3.8-Flash-Next routed-expert
geometry on 2, 4 or 8 EP ranks, and that `--moe-backend auto` selects for a
Qwen4Exp target on DEP2/4/8 (data and expert parallel, TP = PP = 1) only.

The 2-GPU tests serve a dummy-weight checkpoint of that geometry with
`vllm serve` on DEP2, checking that `auto` runs it on the megakernel, and
check that re-created process groups get a fresh workspace.

The 4-GPU tests build two ModelOpt NVFP4 MoE layers on DEP4, load random
experts through the layer's weight loader and the NVFP4 oracle (or hand the
processed tensors of one to the other, as the weight cache does), and compare
their outputs, routed by the megakernel from the router logits and on vLLM's
top-k routing, with the single-GPU FlashInfer CuTeDSL MoE (the
`FLASHINFER_CUTEDSL` backend's kernel) over the same kernel-format weights of
all 512 experts, gathered from the ranks. Their bodies take the EP size from
the process group.
"""

import copy
import json
import weakref

import numpy as np
import pytest
import regex as re
import torch
from transformers import Qwen3MoeConfig, Qwen4ExpConfig, Qwen4ExpTextConfig

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from tests.distributed.eplb_utils import distributed_run
from tests.models.qwen4_exp.nvidia.qwen4_mega_moe_utils import (
    HIDDEN,
    INTER,
    NUM_EXPERTS,
    TOP_K,
    RandomExperts,
    dep_rank,
    load_experts,
    make_flashinfer_reference,
    make_layer,
    mega_moe_of,
    new_layer,
    route,
)
from tests.utils import RemoteOpenAIServer
from vllm.config import (
    EPLBConfig,
    KernelConfig,
    LoadConfig,
    LoRAConfig,
    ModelConfig,
    OffloadConfig,
    ParallelConfig,
    PrefetchOffloadConfig,
    SpeculativeConfig,
    UVAOffloadConfig,
    VllmConfig,
)
from vllm.config.kernel import PASSTHROUGH_ALL2ALL_BACKEND, QWEN4_MEGA_MOE
from vllm.config.quantization import QuantizationConfigArgs
from vllm.distributed import get_ep_group
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
)
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.all2all_utils import (
    maybe_make_prepare_finalize,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import (
    NvFp4MoeBackend,
    select_nvfp4_moe_backend,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.passthrough import (
    PassThroughPrepareAndFinalize,
    PassThroughPrepareAndFinalizeMonolithic,
)
from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
    RoutedExpertsSink,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kNvfp4Dynamic,
    kNvfp4DynamicToken,
    kNvfp4Static,
)
from vllm.model_executor.model_loader.reload import finish_reload, start_reload
from vllm.model_executor.utils import weights_already_processed
from vllm.models.qwen4_exp.nvidia.cutedsl_mega_moe.adapter import (
    qwen4_mega_moe_unsupported_reasons,
    supports_current_device,
)
from vllm.models.qwen4_exp.nvidia.cutedsl_mega_moe.deployment import (
    maybe_select_qwen4_mega_moe,
    qwen4_mega_moe_deployment_unsupported_reasons,
)
from vllm.models.qwen4_exp.nvidia.cutedsl_mega_moe.experts import (
    Qwen4MegaMoEExperts,
    Qwen4MegaMoEExpertsMonolithic,
)
from vllm.models.qwen4_exp.nvidia.cutedsl_mega_moe.layout import (
    LAMPORT_DISPATCH_ROWS,
    LAMPORT_ROWS,
)
from vllm.models.qwen4_exp.nvidia.cutedsl_mega_moe.variants import (
    default_tuning,
    select_variants,
)
from vllm.platforms.interface import DeviceCapability
from vllm.utils.network_utils import get_open_port, get_open_ports_list

EP_SIZE = 4
CAPACITY = 512
# Tokens per rank of two steps (ranks 0-7): the first runs the large-batch
# tactics, the second the small-batch ones. Ranks differ, as DP ranks do.
STEPS = ((300, 1, 37, 128, 5, 64, 1, 200), (1, 3, 2, 1, 1, 2, 4, 2))
# The streaming dispatch runs only on large steps (from 6400 tokens per rank
# on DEP4).
STREAMING_CAPACITY = 8192
# The megakernel and the reference share weights and activation quantization;
# they differ in accumulation order and bf16 rounding of partial sums (~5e-3).
MAX_REL_L2 = 1e-2

requires_sm100 = pytest.mark.skipif(
    not supports_current_device(),
    reason="The Qwen4 MoE megakernel requires SM100 or SM103",
)


def _moe_config(
    all2all_backend: str = PASSTHROUGH_ALL2ALL_BACKEND,
    enable_eplb: bool = False,
    **overrides,
) -> FusedMoEConfig:
    parallel = FusedMoEParallelConfig(
        tp_size=1,
        tp_rank=0,
        pcp_size=1,
        pcp_rank=0,
        dp_size=EP_SIZE,
        dp_rank=0,
        ep_size=EP_SIZE,
        ep_rank=0,
        sp_size=1,
        use_ep=True,
        all2all_backend=all2all_backend,
        enable_eplb=enable_eplb,
    )
    kwargs = dict(
        num_experts=NUM_EXPERTS,
        experts_per_token=TOP_K,
        hidden_dim=HIDDEN,
        intermediate_size=INTER,
        num_local_experts=NUM_EXPERTS // EP_SIZE,
        num_logical_experts=NUM_EXPERTS,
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


@pytest.mark.usefixtures("default_vllm_config")
def test_explicit_backend_refuses_a_swiglu_clamp():
    with pytest.raises(ValueError, match="does not apply the SwiGLU clamp"):
        select_nvfp4_moe_backend(
            _moe_config(swiglu_limit=7.0), kNvfp4Static, kNvfp4Dynamic
        )


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({}, None),
        (
            {"all2all_backend": "allgather_reducescatter"},
            "all2all backend allgather_reducescatter",
        ),
        ({"has_bias": True}, "expert bias"),
        ({"swiglu_limit": 7.0}, "SwiGLU clamp"),
        ({"swiglu_alpha": 1.702}, "custom SwiGLU alpha or beta"),
        ({"skip_final_all_reduce": True}, "skip_final_all_reduce"),
    ],
)
def test_layer_unsupported_reasons(overrides, reason):
    """A layer checks only what the deployment check cannot see: the bound
    pass-through all2all and the expert features of the model."""
    reasons = qwen4_mega_moe_unsupported_reasons(_moe_config(**overrides))
    assert reasons == (() if reason is None else (reason,))


@requires_sm100
@pytest.mark.usefixtures("default_vllm_config")
@pytest.mark.parametrize("cls", [Qwen4MegaMoEExpertsMonolithic, Qwen4MegaMoEExperts])
def test_is_supported_config_on_blackwell(cls):
    def is_supported(moe, activation_key=kNvfp4Dynamic):
        return cls.is_supported_config(
            cls,
            moe,
            kNvfp4Static,
            activation_key,
            mk.FusedMoEActivationFormat.Standard,
        )

    assert is_supported(_moe_config()) == (True, None)
    supported, reason = is_supported(_moe_config(), kNvfp4DynamicToken)
    assert not supported and "quantization scheme" in reason
    supported, reason = is_supported(_moe_config(has_bias=True))
    assert not supported and "expert bias" in reason


@requires_sm100
@pytest.mark.usefixtures("default_vllm_config")
@pytest.mark.parametrize(
    ("overrides", "experts_cls"),
    [
        ({}, Qwen4MegaMoEExpertsMonolithic),
        (
            {"routing_method": RoutingMethodType.RenormalizeNaive},
            Qwen4MegaMoEExpertsMonolithic,
        ),
        ({"require_routing_replay_capture": True}, Qwen4MegaMoEExpertsMonolithic),
        ({"enable_eplb": True}, Qwen4MegaMoEExperts),
        ({"router_logits_dtype": torch.float32}, Qwen4MegaMoEExperts),
        ({"routing_method": RoutingMethodType.Default}, Qwen4MegaMoEExperts),
    ],
)
def test_megakernel_routes_unless_vllm_must(overrides, experts_cls):
    """The megakernel routes from the bf16 router logits itself (softmax top-k,
    renormalized; it also captures the routed experts) and runs on vLLM's
    top-k with EPLB, whose expert map and load statistics vLLM's router
    applies, or another routing; each with its pass-through prepare/finalize."""
    moe = _moe_config(**overrides)
    assert select_nvfp4_moe_backend(moe, kNvfp4Static, kNvfp4Dynamic) == (
        NvFp4MoeBackend.QWEN4_MEGA_MOE,
        experts_cls,
    )
    monolithic = experts_cls.is_monolithic()
    assert type(maybe_make_prepare_finalize(moe, None, use_monolithic=monolithic)) is (
        PassThroughPrepareAndFinalizeMonolithic
        if monolithic
        else PassThroughPrepareAndFinalize
    )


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


_QWEN4_EXP_LAYERS = "model.language_model.layers"


def _mixed_precision(experts_prefix: str, experts_algo: str = "NVFP4") -> dict:
    """ModelOpt MIXED_PRECISION like nvidia/Qwen3.8-Flash-Next-NVFP4: NVFP4
    routed experts, an FP8 MTP head."""
    return {
        "quant_method": "modelopt",
        "quant_algo": "MIXED_PRECISION",
        "quantized_layers": {
            **{
                f"{experts_prefix}.{i}.mlp.experts": {
                    "quant_algo": experts_algo,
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


def _write_checkpoint(path, config, experts_prefix: str) -> str:
    """A config-only checkpoint, quantized like `_mixed_precision`."""
    config.save_pretrained(path)
    with open(path / "config.json") as f:
        hf_config = json.load(f)
    hf_config["quantization_config"] = _mixed_precision(experts_prefix)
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
    # Below one warp of KV elements per token, reshape_and_cache_flash spins.
    head_dim=32,
    dtype="bfloat16",
)


@pytest.fixture(scope="module")
def qwen4_checkpoint(tmp_path_factory) -> str:
    """Qwen3.8-Flash-Next NVFP4's MoE geometry, otherwise tiny."""
    text_config = Qwen4ExpTextConfig(
        **_GEOMETRY,
        shared_expert_intermediate_size=INTER,
        layer_types=["linear_attention", "full_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        output_gate_type="sigmoid",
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
    return _write_checkpoint(path, config, _QWEN4_EXP_LAYERS)


@pytest.fixture(scope="module")
def qwen4_model_config(qwen4_checkpoint) -> ModelConfig:
    return ModelConfig(model=qwen4_checkpoint, skip_tokenizer_init=True)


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
    """The configs of a deployment on one host, not yet resolved against the
    model."""
    parallel = {
        "enable_expert_parallel": True,
        "data_parallel_size_local": parallel.get("data_parallel_size", 1),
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


def _text_config(**overrides) -> dict:
    return {"hf_overrides": {"text_config": overrides}}


def _quantization(quantization_config: dict) -> dict:
    return {"hf_overrides": {"quantization_config": quantization_config}}


def _quantization_config(**args) -> dict:
    return {"quantization_config": QuantizationConfigArgs(**args)}


_EXTERNAL_LB = {
    "data_parallel_size": 2,
    "data_parallel_size_local": 1,
    "data_parallel_external_lb": True,
    "data_parallel_rank": 1,
}
_EXTERNAL_LAUNCHER = {"distributed_executor_backend": "external_launcher"}
_RAY = {"distributed_executor_backend": "ray"}
_LOCALITY_DOMAINS = {"env": {"VLLM_USE_LOCALITY_DOMAINS": "1"}}
_W4A16 = _quantization(_mixed_precision(_QWEN4_EXP_LAYERS, "W4A16_NVFP4"))
# Quark's NVFP4 W4A4 has ModelOpt's quant keys but not its experts method.
_QUARK_NVFP4 = _quantization(
    {
        "quant_method": "quark",
        "export": {"pack_method": "reorder", "kv_cache_group": []},
        "global_quant_config": {
            name: [
                {
                    "dtype": "fp4",
                    "qscheme": "per_group",
                    "group_size": 16,
                    "is_dynamic": dynamic,
                },
                {"dtype": "fp8_e4m3", "qscheme": "per_tensor", "is_dynamic": False},
            ]
            for name, dynamic in (("weight", False), ("input_tensors", True))
        },
        "layer_quant_config": {},
        "exclude": [],
    }
)
_CHECKPOINT = {"enable_sleep_mode": True, "checkpoint_prepare_on_startup": True}


@pytest.mark.parametrize(
    ("change", "reasons"),
    [
        ({}, ()),
        (
            {
                "data_parallel_size": 8,
                "data_parallel_size_local": 4,
                "multi_node_nvlink": True,
            },
            (),
        ),
        ({"other_model": True}, ("model architecture ['Qwen3MoeForCausalLM']",)),
        (_text_config(hidden_size=4096), ("hidden size 4096",)),
        (_W4A16, ("routed experts run as nvfp4/None",)),
        (_QUARK_NVFP4, ("routed experts quantized by quark",)),
        (
            _quantization(_mixed_precision(_QWEN4_EXP_LAYERS, "FP8")),
            ("routed experts: Cannot determine the checkpoint format",),
        ),
        (
            {"data_parallel_size": 3, "tensor_parallel_size": 2},
            ("data parallel size 3", "tensor parallel size 2"),
        ),
        (
            {"data_parallel_size": 8, "data_parallel_size_local": 4},
            ("several hosts without multi-node NVLink",),
        ),
        # Each external-LB launch only knows its own DP rank: an explicit choice
        # trusts that the ranks share a host, `auto` does not.
        (_EXTERNAL_LB, ()),
        ({**_EXTERNAL_LB, "auto": True}, ("external DP load balancing",)),
        ({**_EXTERNAL_LB, "auto": True, "multi_node_nvlink": True}, ()),
        # So does an external launcher (e.g. torchrun), which places the ranks.
        (_EXTERNAL_LAUNCHER, ()),
        ({**_EXTERNAL_LAUNCHER, "auto": True}, ("an external launcher",)),
        ({**_EXTERNAL_LAUNCHER, "auto": True, "multi_node_nvlink": True}, ()),
        # So does Ray's executor with local DP ranks, which places the workers.
        (_RAY, ()),
        ({**_RAY, "auto": True}, ("Ray",)),
        ({**_RAY, "auto": True, "multi_node_nvlink": True}, ()),
        # The routed experts run as the checkpoint's NVFP4 W4A4 only without a
        # quantization_config that requantizes them or overrides their
        # activation.
        (
            _quantization_config(moe={"activation": "nvfp4_per_token"}),
            ("routed experts run as nvfp4/nvfp4_per_token",),
        ),
        (
            _quantization_config(moe={"weight": "nvfp4"}),
            ("routed experts run as nvfp4/nvfp4_per_token",),
        ),
        (
            _quantization_config(moe={"weight": "mxfp4"}),
            ("routed experts run as mxfp4/mxfp4",),
        ),
        # One requantized layer is enough.
        (
            _quantization_config(targets={"*.layers.1.mlp.experts": "mxfp4"}),
            ("routed experts run as mxfp4/mxfp4",),
        ),
        (_quantization_config(targets={"*.self_attn.*": "mxfp8"}), ()),
        (
            {"all2all_backend": "deepep_low_latency", "lora": True},
            ("all2all backend deepep_low_latency", "LoRA"),
        ),
        (
            {
                "all2all_backend": "deepep_low_latency",
                "ubatch_size": 2,
                "enable_eplb": True,
                "enable_elastic_ep": True,
                # async EPLB with elastic EP needs NIXL
                "eplb_config": EPLBConfig(use_async=False),
            },
            ("all2all backend", "micro-batching", "elastic EP"),
        ),
        # The model hook runs before VllmConfig sets the redundant expert count
        # from an initial placement plan.
        ({"eplb_plan_slots": NUM_EXPERTS, "auto": True}, ()),
        (
            {"eplb_plan_slots": NUM_EXPERTS + 4, "auto": True},
            ("4 redundant EPLB experts",),
        ),
        ({"eplb_plan_slots": NUM_EXPERTS + 4}, ("4 redundant EPLB experts",)),
        ({"all2all_timeout_seconds": 5}, ("--all2all-timeout-seconds",)),
        (
            {"all2all_timeout_seconds": 5, "auto": True},
            ("--all2all-timeout-seconds",),
        ),
        ({"capability": DeviceCapability(9, 0)}, ("device capability 9.0",)),
        ({"capability": DeviceCapability(10, 7)}, ("device capability 10.7",)),
        ({"env": {"VLLM_BATCH_INVARIANT": "1"}}, ("VLLM_BATCH_INVARIANT=1",)),
        (_LOCALITY_DOMAINS, ("VLLM_USE_LOCALITY_DOMAINS=1",)),
        ({**_LOCALITY_DOMAINS, "auto": True}, ("VLLM_USE_LOCALITY_DOMAINS=1",)),
        # Routing simulations route in the kernel only from router logits.
        ({"env": {"VLLM_MOE_ROUTING_SIMULATION_STRATEGY": "uniform_random"}}, ()),
        (
            {"env": {"VLLM_MOE_ROUTING_SIMULATION_STRATEGY": "normal_routing"}},
            ("VLLM_MOE_ROUTING_SIMULATION_STRATEGY=normal_routing",),
        ),
        # `auto` checks the quantization of the routed experts last, and only if
        # all else is met.
        ({**_W4A16, "lora": True}, ("LoRA", "routed experts run as nvfp4/None")),
        ({**_W4A16, "lora": True, "auto": True}, ("LoRA",)),
        (
            {
                "offload_config": OffloadConfig(
                    prefetch=PrefetchOffloadConfig(
                        offload_group_size=2, offload_params={"w13_weight", "w2_weight"}
                    )
                )
            },
            ("CPU weight offloading",),
        ),
        (
            {"offload_config": OffloadConfig(uva=UVAOffloadConfig(cpu_offload_gb=4))},
            ("CPU weight offloading",),
        ),
        (_CHECKPOINT, ("--checkpoint-prepare-on-startup",)),
        ({**_CHECKPOINT, "auto": True}, ("--checkpoint-prepare-on-startup",)),
    ],
)
def test_deployment_requirements(
    qwen4_checkpoint, other_model_config, change, reasons, monkeypatch, tmp_path
):
    """`auto` picks the megakernel exactly where no requirement is unmet, and
    an explicit qwen4_mega_moe fails naming every unmet one. Each row changes
    the NVFP4 Qwen4Exp on DEP4 on one SM100 host, for an explicit choice
    unless it sets `auto`."""
    change = dict(change)
    for name, value in change.pop("env", {}).items():
        monkeypatch.setenv(name, value)
    if change.get("distributed_executor_backend") == "external_launcher":
        # The launcher's rank env; ParallelConfig also sets this one.
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    if change.get("distributed_executor_backend") == "ray":
        # No Ray cluster runs: only the configs are built.
        monkeypatch.setattr(
            "vllm.v1.executor.ray_utils.assert_ray_available", lambda: None
        )
    if slots := change.pop("eplb_plan_slots", None):
        # One MoE layer whose extra slots hold the first experts again.
        plan = str(tmp_path / "plan.npz")
        phys2log = np.arange(slots)[None] % NUM_EXPERTS
        np.savez(plan, phys2log=phys2log, layer_ids=[0], world_size=4)
        change.update(enable_eplb=True, eplb_config=EPLBConfig(initial_placement=plan))
    if change.pop("other_model", False):
        model_config = other_model_config
    else:
        model_config = ModelConfig(
            model=qwen4_checkpoint,
            skip_tokenizer_init=True,
            hf_overrides=change.pop("hf_overrides", {}),
            quantization_config=change.pop("quantization_config", None),
            enable_sleep_mode=change.pop("enable_sleep_mode", False),
            checkpoint_prepare_on_startup=change.pop(
                "checkpoint_prepare_on_startup", False
            ),
        )
    capability = change.pop("capability", DeviceCapability(10, 0))
    multi_node_nvlink = change.pop("multi_node_nvlink", False)
    auto = change.pop("auto", False)
    offload_config = change.pop("offload_config", None)
    timeout = change.pop("all2all_timeout_seconds", None)
    vllm_config = _deployment(model_config, **{"data_parallel_size": 4, **change})
    if offload_config is not None:
        vllm_config.offload_config = offload_config
    # The model hook sees it before VllmConfig rejects it for the regular all2all
    # backends.
    vllm_config.parallel_config.all2all_timeout_seconds = timeout
    unmet = qwen4_mega_moe_deployment_unsupported_reasons(
        vllm_config, capability, multi_node_nvlink=multi_node_nvlink, auto=auto
    )
    assert len(unmet) == len(reasons), unmet
    for reason, expected in zip(unmet, reasons):
        assert expected in reason, unmet


def test_auto_keeps_explicit_backends_and_other_models(
    qwen4_model_config, other_model_config
):
    """Any explicit --moe-backend opts out of the automatic choice, and `auto`
    stays for other architectures."""
    for model_config, moe_backend in (
        (qwen4_model_config, "flashinfer_cutedsl"),
        (other_model_config, "auto"),
    ):
        vllm_config = _deployment(model_config, moe_backend, data_parallel_size=4)
        maybe_select_qwen4_mega_moe(vllm_config)
        assert vllm_config.kernel_config.moe_backend == moe_backend


def _resolved(
    model_config: ModelConfig,
    moe_backend: str,
    draft_moe_backend: str | None = None,
    mtp: bool = False,
    **parallel,
) -> VllmConfig:
    parallel_config = ParallelConfig(enable_expert_parallel=True, **parallel)
    speculative_config = None
    if mtp:
        speculative_config = SpeculativeConfig(
            method="mtp",
            num_speculative_tokens=1,
            moe_backend=draft_moe_backend,
            target_model_config=model_config,
            target_parallel_config=parallel_config,
        )
    return VllmConfig(
        model_config=copy.deepcopy(model_config),
        load_config=LoadConfig(load_format="dummy"),
        parallel_config=parallel_config,
        kernel_config=KernelConfig(moe_backend=moe_backend),
        speculative_config=speculative_config,
    )


_DEP2_SERVER_ARGS = [
    "--load-format",
    "dummy",
    "--skip-tokenizer-init",
    "--language-model-only",
    "--data-parallel-size",
    "2",
    "--enable-expert-parallel",
    "--max-model-len",
    "64",
    "--max-num-seqs",
    "4",
    "--kv-cache-memory-bytes",
    str(64 << 20),
    "--gpu-memory-utilization",
    "0.5",
    "--compilation-config",
    '{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}',
]


@requires_sm100
def test_dep2_server_serves_on_auto_selected_megakernel(qwen4_checkpoint, capfd):
    """`vllm serve` on DEP2 without `--moe-backend` runs the routed experts on
    the megakernel and completes a batch of token-id prompts."""
    if torch.accelerator.device_count() < 2:
        pytest.skip("Need at least 2 GPUs")
    max_tokens = 8
    with RemoteOpenAIServer(qwen4_checkpoint, _DEP2_SERVER_ARGS) as server:
        completion = server.get_client().completions.create(
            model=qwen4_checkpoint,
            prompt=[[2, 3, 4], [5, 6], [7, 8, 9, 10], [11]],
            max_tokens=max_tokens,
            temperature=0.0,
            extra_body={"ignore_eos": True, "return_token_ids": True},
        )
    assert [len(choice.token_ids) for choice in completion.choices] == [max_tokens] * 4
    log = capfd.readouterr().out
    assert "moe_backend='auto': using qwen4_mega_moe on DEP2." in log
    # The model's table of selected backends: both MoE layers.
    assert re.search(r"moe\s+\|\s+2\s+\|\s+Qwen4MegaMoEExpertsMonolithic ", log)


@requires_sm100
def test_auto_resolves_to_the_explicit_config(qwen4_model_config):
    """On DEP4 `auto` yields the config of an explicit qwen4_mega_moe."""
    for moe_backend in ("auto", QWEN4_MEGA_MOE):
        vllm_config = _resolved(
            qwen4_model_config,
            moe_backend,
            data_parallel_size=4,
            data_parallel_size_local=4,
        )
        assert vllm_config.kernel_config.moe_backend == QWEN4_MEGA_MOE
        assert vllm_config.parallel_config.all2all_backend == (
            PASSTHROUGH_ALL2ALL_BACKEND
        )


@requires_sm100
@pytest.mark.parametrize("draft_moe_backend", [None, "flashinfer_trtllm"])
@pytest.mark.parametrize("moe_backend", ["auto", QWEN4_MEGA_MOE])
def test_mtp_draft_leaves_the_megakernel(
    qwen4_model_config, moe_backend, draft_moe_backend
):
    """The MTP head, whose experts the megakernel cannot run, gets `auto` (or
    keeps its explicit backend) with the regular all2all, on the target's DP
    port, whether the target's qwen4_mega_moe is automatic or explicit."""
    vllm_config = _resolved(
        qwen4_model_config,
        moe_backend,
        draft_moe_backend,
        mtp=True,
        data_parallel_size=4,
        data_parallel_size_local=4,
    )
    assert vllm_config.kernel_config.moe_backend == QWEN4_MEGA_MOE
    assert vllm_config.speculative_config is not None
    draft = vllm_config.speculative_config.apply_draft_overrides(vllm_config)
    assert draft.kernel_config.moe_backend == (draft_moe_backend or "auto")
    assert draft.parallel_config.all2all_backend == "allgather_reducescatter"
    assert draft.parallel_config.data_parallel_master_port == (
        vllm_config.parallel_config.data_parallel_master_port
    )
    assert vllm_config.parallel_config.all2all_backend == PASSTHROUGH_ALL2ALL_BACKEND


@requires_sm100
def test_auto_keeps_the_default_on_unsupported_deployments(qwen4_model_config):
    vllm_config = _resolved(qwen4_model_config, "auto", data_parallel_size=3)
    assert vllm_config.kernel_config.moe_backend == "auto"
    assert vllm_config.parallel_config.all2all_backend != PASSTHROUGH_ALL2ALL_BACKEND
    with pytest.raises(ValueError, match=re.escape("data parallel size 3")):
        _resolved(qwen4_model_config, QWEN4_MEGA_MOE, data_parallel_size=3)


@pytest.mark.parametrize("moe_backend", ["auto", "flashinfer_trtllm", QWEN4_MEGA_MOE])
def test_only_the_megakernel_refuses_process_checkpoints(moe_backend):
    """Its workspace keeps the memory of peer GPUs mapped."""
    reason = KernelConfig(moe_backend=moe_backend).checkpoint_unsupported_reason()
    assert (reason is not None) == (moe_backend == QWEN4_MEGA_MOE)


@pytest.mark.parametrize("ep", [2, 4, 8])
def test_select_variants_keeps_the_kernel_invariants(ep):
    """Every hint picks kernels that work together: TcGemm's own tables only
    with TcGemm, no direct writes or streaming with TcGemm, the Lamport
    combine only without the cursor and the direct writes, the Lamport
    dispatch only into TcGemm's own tables, re-armed by the Lamport combine
    and within its landing rows, the early trigger only for FC1 behind the
    small DispatchSort, the late TcGemm trigger only after the Lamport
    dispatch."""
    tuning = default_tuning(ep, LAMPORT_ROWS)
    assert select_variants(tuning, 1).lamport_rows
    for hint in range(1, 16385):
        v = select_variants(tuning, hint)
        assert not v.own_tables or (v.tc and v.tc_own_hint >= hint), hint
        assert not (v.tc and (v.direct or v.stream)), hint
        assert not v.lamport or not (v.dyn or v.direct), hint
        assert not v.lamport_rows or (
            v.lamport
            and v.lamport_rows == v.tc_own_hint
            and ep * v.lamport_rows <= LAMPORT_DISPATCH_ROWS
        ), hint
        assert not v.early_trigger or (v.small_dispatch and not v.tc), hint
        assert not v.late_trigger or v.lamport_rows, hint
        assert not v.chunked or (v.dyn and not v.small_combine), hint
        assert not v.stream or not (v.small_dispatch or v.pair), hint


def _rel_l2(output: torch.Tensor, expected: torch.Tensor) -> float:
    expected = expected.float()
    return ((output.float() - expected).norm() / expected.norm()).item()


def _streaming_steps(workspace, world_size: int) -> list[list[int]]:
    """Two steps on the streaming dispatch: the largest rank at its first size
    and at the capacity, the other ranks below."""
    first = next(
        (
            hint
            for hint in range(1, workspace.cap + 1)
            if select_variants(workspace.tuning, hint).stream
        ),
        None,
    )
    assert first is not None, f"no streaming dispatch on DEP{world_size}"
    return [
        [max(1, size * share // 8) for share in (8, 1, 5, 3, 7, 2, 6, 4)][:world_size]
        for size in (first, workspace.cap)
    ]


def _layers_match_reference(
    env: dict[str, str], world_size: int, port: int, streaming: bool = False
):
    capacity = STREAMING_CAPACITY if streaming else CAPACITY
    with dep_rank(env, port, capacity) as vllm_config:
        rank = torch.distributed.get_rank()
        device = torch.device("cuda", torch.accelerator.current_device_index())
        layers = [
            make_layer(index, device, RandomExperts(1000 * index, device))
            for index in range(2)
        ]
        references = [make_flashinfer_reference(layer) for layer in layers]
        mega_moe = [mega_moe_of(layer) for layer in layers]
        from vllm.models.qwen4_exp.nvidia.cutedsl_mega_moe.runtime import get_workspace

        group = get_ep_group().device_group
        workspace = get_workspace(group, capacity, device)
        # Layers are bound to the workspace: it cannot grow.
        with pytest.raises(RuntimeError, match="fewer than"):
            get_workspace(group, 2 * capacity, device)
        if streaming:
            steps = _streaming_steps(workspace, world_size)
        else:
            steps = [list(step[:world_size]) for step in STEPS]

        generator = torch.Generator(device=device).manual_seed(rank)
        inputs = []
        for step in steps:
            hidden_states = 0.5 * torch.randn(
                step[rank], HIDDEN, generator=generator, device=device
            )
            router_logits = torch.randn(
                step[rank], NUM_EXPERTS, generator=generator, device=device
            )
            inputs.append((step, hidden_states.bfloat16(), router_logits.bfloat16()))

        expected = {}
        for index, (layer, reference) in enumerate(zip(layers, references)):
            # each step's capture is checked before the next one reuses the sink
            captured: list[torch.Tensor] = []
            layer.routed_experts.routing_sink = RoutedExpertsSink(
                layer.routed_experts.moe_config, captured.append
            )
            for step_index, (step, hidden_states, router_logits) in enumerate(inputs):
                topk_ids, topk_weights = route(hidden_states, router_logits)
                expected[index, step_index] = reference(
                    hidden_states, topk_ids, topk_weights
                )
                # The last quarter of the rows is DP padding: no experts.
                m = step[rank]
                padding = torch.arange(m, device=device) >= m - m // 4
                with set_forward_context(
                    None,
                    vllm_config,
                    num_tokens=m,
                    num_tokens_across_dp=torch.tensor(step, dtype=torch.int32),
                    is_padding=padding,
                ):
                    output = layer(hidden_states, router_logits)
                # The megakernel on vLLM's top-k, as with EPLB.
                routed = torch.empty_like(hidden_states)
                mega_moe[index](
                    hidden_states, topk_ids, topk_weights, routed, max(step)
                )
                torch.accelerator.synchronize()
                case = f"rank {rank}, layer {index}, tokens {step}"
                for name, out, rows in (
                    ("routed from the logits", output, ~padding),
                    ("on vLLM's top-k", routed, slice(None)),
                ):
                    rel_l2 = _rel_l2(out[rows], expected[index, step_index][rows])
                    assert rel_l2 < MAX_REL_L2, f"{case}, {name}: rel-L2 {rel_l2}"
                assert not output[padding].any(), f"{case}: padding rows routed"
                ids = topk_ids.masked_fill(padding.unsqueeze(1), -1)
                assert torch.equal(captured[-1], ids.to(torch.int16)), (
                    f"{case}: captured routed experts"
                )
            layer.routed_experts.routing_sink = None

        # A captured step replays on new inputs.
        step, hidden_states, router_logits = inputs[1]
        output = torch.empty_like(hidden_states)
        # The hint is the largest step over the ranks: less would drop rows.
        with pytest.raises(ValueError, match="largest token count"):
            mega_moe[0].route(
                hidden_states, router_logits, output, num_tokens_hint=step[rank] - 1
            )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            mega_moe[0].route(
                hidden_states, router_logits, output, num_tokens_hint=max(step)
            )
        hidden_states.copy_(torch.randn_like(hidden_states))
        router_logits.copy_(router_logits.flip(-1))
        graph.replay()
        torch.accelerator.synchronize()
        rel_l2 = _rel_l2(
            output,
            references[0](hidden_states, *route(hidden_states, router_logits)),
        )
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

        # A weight reload (`reload_weights` after sleep level 2, weight updates)
        # processes new experts on fresh tensors and copies them into the layer's
        # storage: the layer runs on the new experts and keeps no second copy.
        expert_bytes = sum(
            weight.numel() * weight.element_size()
            for weight in layers[1].get_expert_weights()
        )
        allocated = torch.accelerator.memory_allocated(device)
        start_reload(layers[1])
        load_experts(layers[1], RandomExperts(7000, device))
        finish_reload(layers[1], vllm_config.model_config, device)
        growth = torch.accelerator.memory_allocated(device) - allocated
        assert growth < expert_bytes // 2, (
            f"rank {rank}: the reload kept {growth} of {expert_bytes} expert bytes"
        )
        reference = make_flashinfer_reference(layers[1])
        step, hidden_states, router_logits = inputs[0]
        with set_forward_context(
            None,
            vllm_config,
            num_tokens=step[rank],
            num_tokens_across_dp=torch.tensor(step, dtype=torch.int32),
        ):
            output = layers[1](hidden_states, router_logits)
        torch.accelerator.synchronize()
        rel_l2 = _rel_l2(
            output, reference(hidden_states, *route(hidden_states, router_logits))
        )
        assert rel_l2 < MAX_REL_L2, f"rank {rank}, after a reload: rel-L2 {rel_l2}"


@requires_sm100
def test_dep4_layers_match_flashinfer_cutedsl_reference():
    """Two layers share one workspace; eager steps with different token counts
    per rank, a CUDA graph replay, an EPLB expert swap and a weight reload all
    match the single-GPU reference."""
    if torch.accelerator.device_count() < EP_SIZE:
        pytest.skip(f"Need at least {EP_SIZE} GPUs")
    distributed_run(_layers_match_reference, EP_SIZE, get_open_port())


@requires_sm100
def test_dep4_streaming_dispatch_matches_flashinfer_cutedsl_reference():
    """The same checks on steps large enough for the streaming dispatch (token
    rows sent beside FC1, whose tiles wait for their expert group): FC1 must
    never read a row before it has landed."""
    if torch.accelerator.device_count() < EP_SIZE:
        pytest.skip(f"Need at least {EP_SIZE} GPUs")
    distributed_run(_layers_match_reference, EP_SIZE, get_open_port(), True)


def _layer_runs_on_pre_processed_weights(
    env: dict[str, str], world_size: int, port: int
):
    with dep_rank(env, port, CAPACITY) as vllm_config:
        rank = torch.distributed.get_rank()
        device = torch.device("cuda", torch.accelerator.current_device_index())
        source = make_layer(0, device, RandomExperts(0, device))
        reference = make_flashinfer_reference(source)
        params = dict(source.routed_experts.named_parameters())
        # The weight cache's deposit moves each processed parameter to new
        # storage (`set_`): the layer must run on it and free the old storage,
        # zeroed here.
        nbytes = sum(p.numel() * p.element_size() for p in params.values())
        allocated = torch.accelerator.memory_allocated(device)
        with torch.no_grad():
            for param in params.values():
                old = param.data
                param.set_(old.clone())
                old.view(torch.uint8).zero_()
            del old
        growth = torch.accelerator.memory_allocated(device) - allocated
        assert growth < nbytes // 2, f"rank {rank}: kept {growth} of {nbytes} bytes"
        stored = {name: p.view(torch.uint8).clone() for name, p in params.items()}
        layer = new_layer(1, device)
        for name, param in params.items():
            layer.routed_experts.register_parameter(
                name, torch.nn.Parameter(param.data, requires_grad=False)
            )
        with weights_already_processed():
            layer.routed_experts.quant_method.process_weights_after_loading(
                layer.routed_experts
            )
        for name, param in params.items():
            assert torch.equal(param.view(torch.uint8), stored[name]), (
                f"rank {rank}: {name} changed"
            )

        generator = torch.Generator(device=device).manual_seed(rank)
        for step in STEPS:
            step = list(step[:world_size])
            m = step[rank]
            hidden_states = (
                0.5
                * torch.randn(m, HIDDEN, generator=generator, device=device).bfloat16()
            )
            router_logits = torch.randn(
                m, NUM_EXPERTS, generator=generator, device=device
            ).bfloat16()
            expected = reference(hidden_states, *route(hidden_states, router_logits))
            for name, moe in (("moved", source), ("pre-processed", layer)):
                with set_forward_context(
                    None,
                    vllm_config,
                    num_tokens=m,
                    num_tokens_across_dp=torch.tensor(step, dtype=torch.int32),
                ):
                    output = moe(hidden_states, router_logits)
                rel_l2 = _rel_l2(output, expected)
                case = f"rank {rank}, {name} layer, tokens {step}"
                assert rel_l2 < MAX_REL_L2, f"{case}: rel-L2 {rel_l2}"


@requires_sm100
def test_dep4_layer_runs_on_pre_processed_weights():
    """A layer whose processed parameters the weight cache's deposit moves to
    new storage runs on it and frees the old one. A layer post-processed from
    those tensors, which the weight cache and model share loaders hand over in
    their shared storage, leaves them unchanged. Both match the reference."""
    if torch.accelerator.device_count() < EP_SIZE:
        pytest.skip(f"Need at least {EP_SIZE} GPUs")
    distributed_run(_layer_runs_on_pre_processed_weights, EP_SIZE, get_open_port())


def _fresh_workspace_per_group(env: dict[str, str], world_size: int, ports: list[int]):
    from vllm.models.qwen4_exp.nvidia.cutedsl_mega_moe.runtime import get_workspace

    previous = None
    for port, capacity in zip(ports, (CAPACITY, CAPACITY, 2 * CAPACITY)):
        with dep_rank(env, port, capacity):
            device = torch.device("cuda", torch.accelerator.current_device_index())
            group = get_ep_group().device_group
            workspace = get_workspace(group, capacity, device)
            assert workspace is not previous, "new groups got the old workspace"
            assert workspace.group is group and workspace.cap == capacity
            assert get_workspace(group, capacity, device) is workspace
            if previous is not None:
                nbytes, released = previous.sl.nbytes, weakref.ref(previous)
                torch.accelerator.empty_cache()
                free = torch.accelerator.get_memory_info()[0]
                del previous
                get_ep_group().barrier()
                torch.accelerator.empty_cache()
                assert released() is None, "the old workspace outlived its holders"
                freed = torch.accelerator.get_memory_info()[0] - free
                assert freed >= nbytes, f"freed {freed} of the old {nbytes} bytes"
            previous = workspace
        destroy_model_parallel()
        destroy_distributed_environment()


@requires_sm100
def test_dep2_recreated_groups_get_a_fresh_workspace():
    """Re-created process groups, which reuse the names of the destroyed ones,
    get a new workspace of the same or a larger capacity while a model may
    still hold the old one, and the old one's memory is freed once its last
    holder drops it."""
    if torch.accelerator.device_count() < 2:
        pytest.skip("Need at least 2 GPUs")
    distributed_run(_fresh_workspace_per_group, 2, get_open_ports_list(3))
