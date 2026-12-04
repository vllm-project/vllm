# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the Qwen4 MoE megakernel backend (`--moe-backend qwen4_mega_moe`).

The single-process tests pin the backend's wiring: a self-dispatching NVFP4
backend that refuses deployments outside the Qwen3.8-Flash-Next routed-expert
geometry on 2, 4 or 8 EP ranks, and that `--moe-backend auto` selects for a
Qwen4Exp target on DEP2/4/8 (data and expert parallel, TP = PP = 1) only.

The 2-GPU test serves a dummy-weight checkpoint of that geometry with
`vllm serve` on DEP2 and checks that `auto` runs it on the megakernel.

The 4-GPU tests build two ModelOpt NVFP4 MoE layers on DEP4, load random
experts through the layer's weight loader and the NVFP4 oracle, and compare
their outputs with the single-GPU FlashInfer CuTeDSL MoE (the
`FLASHINFER_CUTEDSL` backend's kernel) over the same kernel-format weights of
all 512 experts, gathered from the ranks. Their bodies take the EP size from
the process group.
"""

import copy
import dataclasses
import json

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
    make_flashinfer_reference,
    make_layer,
    mega_moe_of,
    route,
)
from tests.utils import RemoteOpenAIServer
from vllm.config import (
    KernelConfig,
    LoadConfig,
    LoRAConfig,
    ModelConfig,
    ParallelConfig,
    SpeculativeConfig,
    VllmConfig,
    WeightTransferConfig,
)
from vllm.config.kernel import (
    MEGA_MOE_BACKENDS,
    PASSTHROUGH_ALL2ALL_BACKEND,
    QWEN4_MEGA_MOE,
    SELF_DISPATCHING_MOE_BACKENDS,
    bind_passthrough_all2all_backend,
)
from vllm.config.parallel import _is_gb200_gb300_or_vr200
from vllm.distributed import get_ep_group
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import (
    NvFp4MoeBackend,
    backend_to_kernel_cls,
    is_global_sf_supported_for_nvfp4_backend,
    map_nvfp4_backend,
    select_nvfp4_moe_backend,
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
from vllm.models.qwen4_exp.nvidia.moe.layout import (
    LAMPORT_DISPATCH_ROWS,
    LAMPORT_ROWS,
)
from vllm.models.qwen4_exp.nvidia.moe.variants import (
    check_landing_rows,
    default_tuning,
    select_variants,
)
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.utils.network_utils import get_open_port

EP_SIZE = 4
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
    all2all_backend: str = PASSTHROUGH_ALL2ALL_BACKEND, **overrides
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
        enable_eplb=False,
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
    supported, reason = is_supported(_moe_config(has_bias=True))
    assert not supported and "expert bias" in reason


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
    model_config: ModelConfig,
    moe_backend: str = "auto",
    lora: bool = False,
    weight_transfer: bool = False,
    **parallel,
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
    if weight_transfer:
        vllm_config.weight_transfer_config = WeightTransferConfig()
    return vllm_config


def _text_config(**overrides) -> dict:
    return {"hf_overrides": {"text_config": overrides}}


def _quantization(quantization_config: dict) -> dict:
    return {"hf_overrides": {"quantization_config": quantization_config}}


@pytest.mark.parametrize(
    ("change", "reasons"),
    [
        ({}, ""),
        ({"data_parallel_size": 2}, ""),
        ({"data_parallel_size": 8}, ""),
        (
            {
                "data_parallel_size": 8,
                "data_parallel_size_local": 4,
                "multi_node_nvlink": True,
            },
            "",
        ),
        (_quantization({"quant_method": "modelopt", "quant_algo": "NVFP4"}), ""),
        ({"data_parallel_size": 1}, "data parallel size 1 (needs 2, 4 or 8)"),
        ({"data_parallel_size": 3}, "data parallel size 3 (needs 2, 4 or 8)"),
        ({"data_parallel_size": 16}, "data parallel size 16 (needs 2, 4 or 8)"),
        ({"tensor_parallel_size": 2}, "tensor parallel size 2 (needs 1)"),
        (
            {"data_parallel_size": 1, "tensor_parallel_size": 4},
            "data parallel size 1 (needs 2, 4 or 8); tensor parallel size 4 (needs 1)",
        ),
        (
            {"enable_expert_parallel": False},
            "expert parallelism off (needs --enable-expert-parallel)",
        ),
        ({"pipeline_parallel_size": 2}, "pipeline parallel size 2 (needs 1)"),
        (
            {"prefill_context_parallel_size": 2},
            "prefill context parallel size 2 (needs 1)",
        ),
        (
            {"data_parallel_size": 8, "data_parallel_size_local": 4},
            (
                "expert parallel ranks on several hosts without multi-node NVLink "
                "(needs one host, or a GB200 / GB300 / VR200 rack)"
            ),
        ),
        (
            {"all2all_backend": "deepep_low_latency"},
            "all2all backend deepep_low_latency",
        ),
        (
            {"all2all_backend": "deepep_low_latency", "enable_dbo": True},
            "all2all backend deepep_low_latency; dual batch overlap",
        ),
        (
            {"expert_placement_strategy": "round_robin"},
            "expert placement round_robin (needs linear)",
        ),
        (
            {"enable_eplb": True, "eplb_config": {"num_redundant_experts": 32}},
            "32 redundant EPLB experts",
        ),
        ({"lora": True}, "LoRA"),
        ({"weight_transfer": True}, "runtime weight transfer"),
        (
            {"capability": DeviceCapability(9, 0)},
            "device capability 9.0 (needs SM100 or SM103)",
        ),
        (
            {"other_model": True},
            (
                "model architecture ['Qwen3MoeForCausalLM'] (needs one of "
                "['Qwen4ExpForCausalLM', 'Qwen4ExpForConditionalGeneration'])"
            ),
        ),
        (_text_config(hidden_size=4096), "hidden size 4096 (needs 2560)"),
        (_text_config(moe_intermediate_size=512), "intermediate size 512 (needs 640)"),
        (_text_config(num_experts=256), "routed experts 256 (needs 512)"),
        (_text_config(num_experts_per_tok=8), "top-k 8 (needs 10)"),
        (_text_config(hidden_act="gelu"), "activation gelu (needs silu)"),
        ({"dtype": "float16"}, "dtype torch.float16 (needs bfloat16)"),
        (
            _quantization(_mixed_precision(_QWEN4_EXP_LAYERS, "FP8_BLOCK_SCALES")),
            "routed experts quantized as ['FP8_BLOCK_SCALES'] (needs NVFP4)",
        ),
    ],
)
def test_deployment_requirements(qwen4_checkpoint, other_model_config, change, reasons):
    """`auto` picks the megakernel exactly where no requirement is unmet, and
    an explicit qwen4_mega_moe fails naming the unmet ones. Each row changes
    the NVFP4 Qwen4Exp on DEP4 on one SM100 host."""
    change = dict(change)
    if change.pop("other_model", False):
        model_config = other_model_config
    else:
        model_config = ModelConfig(
            model=qwen4_checkpoint,
            skip_tokenizer_init=True,
            dtype=change.pop("dtype", "auto"),
            hf_overrides=change.pop("hf_overrides", {}),
        )
    capability = change.pop("capability", DeviceCapability(10, 0))
    multi_node_nvlink = change.pop("multi_node_nvlink", False)
    vllm_config = _deployment(model_config, **{"data_parallel_size": 4, **change})
    unmet = qwen4_mega_moe_deployment_unsupported_reasons(
        vllm_config, capability, multi_node_nvlink=multi_node_nvlink
    )
    assert "; ".join(unmet) == reasons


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


def test_explicit_megakernel_names_every_unmet_requirement(qwen4_model_config):
    vllm_config = _deployment(
        qwen4_model_config, QWEN4_MEGA_MOE, data_parallel_size=3, tensor_parallel_size=2
    )
    reasons = qwen4_mega_moe_deployment_unsupported_reasons(
        vllm_config,
        current_platform.get_device_capability(),
        multi_node_nvlink=_is_gb200_gb300_or_vr200(),
    )
    assert reasons[:2] == [
        "data parallel size 3 (needs 2, 4 or 8)",
        "tensor parallel size 2 (needs 1)",
    ]
    with pytest.raises(ValueError, match=re.escape("; ".join(reasons))):
        validate_qwen4_mega_moe_deployment(vllm_config)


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


@requires_sm100
def test_dep2_server_serves_on_auto_selected_megakernel(qwen4_checkpoint, capfd):
    """`vllm serve` on DEP2 without `--moe-backend` runs the routed experts on
    the megakernel and completes a batch of token-id prompts."""
    if torch.accelerator.device_count() < 2:
        pytest.skip("Need at least 2 GPUs")
    max_tokens = 8
    server_args = [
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
        "--compilation-config",
        '{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}',
    ]
    with RemoteOpenAIServer(qwen4_checkpoint, server_args) as server:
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
    assert re.search(r"moe\s+\|\s+2\s+\|\s+Qwen4MegaMoEExperts ", log)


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
def test_mtp_draft_leaves_the_megakernel(qwen4_model_config, draft_moe_backend):
    """The MTP head, whose experts the megakernel cannot run, gets `auto` (or
    keeps its explicit backend) with the regular all2all, on the target's DP
    port."""
    vllm_config = _resolved(
        qwen4_model_config,
        "auto",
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


@pytest.mark.parametrize("ep", [2, 4, 8])
def test_select_variants_keeps_the_kernel_invariants(ep):
    """Every hint picks kernels that work together: TcGemm's own tables only
    with TcGemm, no direct writes or streaming with TcGemm, the Lamport
    combine only without the cursor and the direct writes, the Lamport
    dispatch only into TcGemm's own tables, re-armed by the Lamport combine
    and within its landing rows, the early trigger only for FC1 behind the
    small DispatchSort."""
    tuning = default_tuning(ep, {}, LAMPORT_ROWS)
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
        assert not v.chunked or (v.dyn and not v.small_combine), hint
        assert not v.stream or not (v.small_dispatch or v.pair), hint


def test_tuning_refuses_unsorted_tables_without_tcgemm():
    """Up to TINY_SORT DispatchSort leaves the tile tables to TcGemm: a
    tuning that sends those sizes to FC1, whose output would then be zero, is
    rejected."""
    tuning = default_tuning(4, {}, LAMPORT_ROWS)
    with pytest.raises(ValueError, match="TINY_SORT must not exceed TC_MAX"):
        dataclasses.replace(tuning, tc_max=tuning.tiny_sort - 1)
    no_tc = dataclasses.replace(tuning, tc_max=0, tiny_sort=0)
    assert not select_variants(no_tc, 1).tc
    with pytest.raises(ValueError, match="unknown switch points"):
        default_tuning(4, {"TC_MAXX": 0}, LAMPORT_ROWS)


def test_tuning_refuses_a_lamport_dispatch_past_its_landing_rows():
    """The Lamport dispatch stores the own-table rows of every source into
    one set of landing rows; a tuning that overflows it is rejected."""
    wide = {"TINY_SORT": 96, "LAMPORT_DISPATCH_MAX": 96}
    assert default_tuning(4, wide, LAMPORT_ROWS).lamport_dispatch_max == 96
    with pytest.raises(ValueError, match="needs 8 x 128 landing rows"):
        default_tuning(8, wide, LAMPORT_ROWS)
    tuning = default_tuning(8, {}, LAMPORT_ROWS)
    with pytest.raises(ValueError, match="needs 8 x 128 landing rows"):
        check_landing_rows(
            dataclasses.replace(tuning, tiny_sort=96, lamport_dispatch_max=96), 8
        )


def _rel_l2(output: torch.Tensor, expected: torch.Tensor) -> float:
    expected = expected.float()
    return ((output.float() - expected).norm() / expected.norm()).item()


def _layers_match_reference(
    env: dict[str, str],
    world_size: int,
    port: int,
    overrides: dict[str, int] | None = None,
):
    with dep_rank(env, port, CAPACITY, overrides) as vllm_config:
        rank = torch.distributed.get_rank()
        device = torch.device("cuda", torch.accelerator.current_device_index())
        layers = [
            make_layer(index, device, RandomExperts(1000 * index, device))
            for index in range(2)
        ]
        references = [make_flashinfer_reference(layer) for layer in layers]
        mega_moe = [mega_moe_of(layer) for layer in layers]
        assert mega_moe[0].workspace is mega_moe[1].workspace
        assert mega_moe[0].workspace.overrides == (overrides or {})
        # The bound layers keep their workspace: no larger one replaces it.
        from vllm.models.qwen4_exp.nvidia.moe.runtime import get_workspace

        with pytest.raises(RuntimeError, match="layers are bound"):
            get_workspace(get_ep_group().device_group, 2 * CAPACITY, device)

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
                    hidden_states, *route(hidden_states, router_logits)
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
        topk_ids, topk_weights = route(hidden_states, router_logits)
        output = torch.empty_like(hidden_states)
        # The hint is the largest step over the ranks: less would drop rows.
        with pytest.raises(ValueError, match="largest token count"):
            mega_moe[0](
                hidden_states,
                topk_ids,
                topk_weights,
                output,
                num_tokens_hint=step[rank] - 1,
            )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            mega_moe[0](
                hidden_states, topk_ids, topk_weights, output, num_tokens_hint=max(step)
            )
        hidden_states.copy_(torch.randn_like(hidden_states))
        new_topk_ids, new_topk_weights = route(hidden_states, router_logits.flip(-1))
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
    streaming = {"STREAM_MIN": 0, "SMALL_DISPATCH": 0, "TINY_SORT": 0}
    _layers_match_reference(env, world_size, port, streaming)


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
