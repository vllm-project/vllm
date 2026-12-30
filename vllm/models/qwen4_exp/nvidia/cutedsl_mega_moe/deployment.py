# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which deployments the Qwen4 MoE megakernel runs, and when `--moe-backend auto`
picks it.

Both are decided while the config is resolved, before the pass-through all2all
is bound and before the MTP draft derives its backend from the target's, so an
automatic choice yields the same config as an explicit `--moe-backend
qwen4_mega_moe`. Each MoE layer then only checks what it binds itself
(`qwen4_mega_moe_unsupported_reasons`, `validate_qwen4_mega_moe_layer`).
"""

from typing import TYPE_CHECKING

import torch

import vllm.envs as envs
from vllm.config.kernel import PASSTHROUGH_ALL2ALL_BACKEND, QWEN4_MEGA_MOE
from vllm.config.parallel import _ep_spans_hosts, _is_gb200_gb300_or_vr200
from vllm.config.quantization import quant_key_name
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kNvfp4Dynamic,
    kNvfp4Static,
)
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability

from .layout import EP_SIZES, HIDDEN, INTER, NUM_EXPERTS, TOPK

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

QWEN4_MEGA_MOE_ARCHITECTURES = frozenset(
    {"Qwen4ExpForConditionalGeneration", "Qwen4ExpForCausalLM"}
)
SUPPORTED_CAPABILITIES = frozenset({(10, 0), (10, 3)})
# The (weight, activation) keys of ModelOpt NVFP4 W4A4 checkpoints.
SUPPORTED_QUANT_KEYS = (kNvfp4Static, kNvfp4Dynamic)
# The backend binds the pass-through all2all in place of these.
_REPLACEABLE_ALL2ALL_BACKENDS = frozenset(
    {"allgather_reducescatter", PASSTHROUGH_ALL2ALL_BACKEND}
)


def _routed_experts_quant_reason(vllm_config: "VllmConfig") -> str | None:
    """How the routed experts of the target model run, if not as ModelOpt
    NVFP4 W4A4, or None."""
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptMixedPrecisionConfig,
        ModelOptNvFp4Config,
    )
    from vllm.model_executor.layers.quantization.utils.config_utils import (
        get_effective_quant_keys,
    )
    from vllm.model_executor.model_loader.utils import (
        configure_quant_config,
        get_model_architecture,
    )

    model_config = vllm_config.model_config
    # `vllm_config.quant_config` is built only after the model's config hook.
    quant_config = vllm_config.get_quantization_config(
        model_config, vllm_config.load_config
    )
    if quant_config is None:
        return "unquantized routed experts (needs ModelOpt NVFP4 W4A4)"
    if not isinstance(
        quant_config, (ModelOptNvFp4Config, ModelOptMixedPrecisionConfig)
    ):
        return (
            f"routed experts quantized by {quant_config.get_name()} "
            "(needs ModelOpt NVFP4 W4A4)"
        )
    model_cls, architecture = get_model_architecture(model_config)
    configure_quant_config(quant_config, model_cls)
    # Qwen4ExpForConditionalGeneration nests Qwen4ExpForCausalLM as
    # `language_model`.
    layers = "model.layers"
    if architecture != "Qwen4ExpForCausalLM":
        layers = f"language_model.{layers}"
    try:
        keys = {
            get_effective_quant_keys(
                quant_config, f"{layers}.{i}.mlp.experts", RoutedExperts
            )
            for i in range(model_config.hf_text_config.num_hidden_layers)
        } - {SUPPORTED_QUANT_KEYS}
    except NotImplementedError as e:
        return f"routed experts: {e}"
    if not keys:
        return None
    run_as = sorted(f"{quant_key_name(w)}/{quant_key_name(a)}" for w, a in keys)
    return f"routed experts run as {', '.join(run_as)} (needs ModelOpt NVFP4 W4A4)"


def qwen4_mega_moe_deployment_unsupported_reasons(
    vllm_config: "VllmConfig",
    capability: DeviceCapability | None,
    *,
    multi_node_nvlink: bool,
    auto: bool,
) -> list[str]:
    """Every requirement of the megakernel that the deployment on GPUs of
    `capability` does not meet; `multi_node_nvlink`: NVLink connects the
    GPUs of several hosts (GB200 / GB300 / VR200 racks); `auto`: for
    `--moe-backend auto` rather than an explicit qwen4_mega_moe, skipping the
    quantization check of the routed experts once another requirement is unmet.

    Expert bias and SwiGLU variants are not in this list: the supported
    architectures build their routed experts without them.
    """
    model_config = vllm_config.model_config
    parallel = vllm_config.parallel_config
    reasons: list[str] = []

    architectures = list(model_config.architectures or ())
    qwen4_exp = bool(QWEN4_MEGA_MOE_ARCHITECTURES.intersection(architectures))
    if not qwen4_exp:
        reasons.append(
            f"model architecture {architectures} (needs one of "
            f"{sorted(QWEN4_MEGA_MOE_ARCHITECTURES)})"
        )
    text_config = model_config.hf_text_config
    for what, value, needed in (
        ("hidden size", getattr(text_config, "hidden_size", None), HIDDEN),
        (
            "intermediate size",
            getattr(text_config, "moe_intermediate_size", None),
            INTER,
        ),
        ("routed experts", getattr(text_config, "num_experts", None), NUM_EXPERTS),
        ("top-k", getattr(text_config, "num_experts_per_tok", None), TOPK),
    ):
        if value != needed:
            reasons.append(f"{what} {value} (needs {needed})")
    hidden_act = getattr(text_config, "hidden_act", None)
    if hidden_act != "silu":
        reasons.append(f"activation {hidden_act} (needs silu)")
    if model_config.dtype != torch.bfloat16:
        reasons.append(f"dtype {model_config.dtype} (needs bfloat16)")

    if not parallel.enable_expert_parallel:
        reasons.append("expert parallelism off (needs --enable-expert-parallel)")
    if parallel.data_parallel_size not in EP_SIZES:
        reasons.append(
            f"data parallel size {parallel.data_parallel_size} (needs 2, 4 or 8)"
        )
    for what, size in (
        ("tensor", parallel.tensor_parallel_size),
        ("pipeline", parallel.pipeline_parallel_size),
        ("prefill context", parallel.prefill_context_parallel_size),
    ):
        if size != 1:
            reasons.append(f"{what} parallel size {size} (needs 1)")
    # Every rank maps the symmetric buffers of all EP ranks over NVLink.
    if not multi_node_nvlink:
        if _ep_spans_hosts(parallel, parallel.data_parallel_size):
            reasons.append(
                "expert parallel ranks on several hosts without multi-node NVLink "
                "(needs one host, or a GB200 / GB300 / VR200 rack)"
            )
        # Each external-LB or Ray DP launch only knows its own DP ranks, and Ray
        # or an external launcher places the workers itself: an explicit
        # choice trusts that they share a host, `auto` does not.
        elif auto and (
            parallel.data_parallel_external_lb
            or parallel.data_parallel_backend == "ray"
            or parallel.use_ray
            or parallel.distributed_executor_backend == "external_launcher"
        ):
            reasons.append(
                "external DP load balancing, Ray or an external launcher without "
                "multi-node NVLink (needs one vLLM launch for all DP ranks, or a "
                "GB200 / GB300 / VR200 rack)"
            )
    all2all = parallel.all2all_backend
    if all2all not in _REPLACEABLE_ALL2ALL_BACKENDS and not (
        all2all == "flashinfer_nvlink_one_sided"
        and parallel._all2all_backend_auto_one_sided
    ):
        reasons.append(f"all2all backend {all2all}")
    # The kernels wait for the other EP ranks without a timeout.
    if parallel.all2all_timeout_seconds is not None:
        reasons.append("--all2all-timeout-seconds")
    if parallel.expert_placement_strategy != "linear":
        reasons.append(
            f"expert placement {parallel.expert_placement_strategy} (needs linear)"
        )
    eplb = parallel.eplb_config
    redundant = eplb.num_redundant_experts
    # The model hook runs before VllmConfig sets the count from the plan.
    if parallel.enable_eplb and redundant is None and eplb.initial_placement:
        from vllm.distributed.eplb import initial_placement

        redundant = initial_placement.load(
            initial_placement.resolve(eplb.initial_placement)
        ).num_redundant_experts(
            model_config.get_num_experts(),
            parallel.tensor_parallel_size
            * parallel.prefill_context_parallel_size
            * parallel.data_parallel_size,
        )
    if parallel.enable_eplb and redundant:
        reasons.append(f"{redundant} redundant EPLB experts")
    # One shared workspace per EP group: no concurrent micro-batches, no EP
    # group that changes at runtime.
    if parallel.use_ubatching:
        reasons.append("micro-batching (dual batch overlap or ubatch size > 1)")
    if parallel.enable_elastic_ep:
        reasons.append("elastic EP")
    if vllm_config.lora_config is not None:
        reasons.append("LoRA")
    # The layer binds the expert weights' device memory at load time; the
    # offloaders move `param.data` (prefetch after loading, UVA to host memory).
    offload = vllm_config.offload_config
    if offload.prefetch.offload_group_size > 0 or offload.uva.cpu_offload_gb > 0:
        reasons.append("CPU weight offloading")
    # The workspace keeps the memory of peer GPUs mapped: no process checkpoints.
    if model_config.checkpoint_prepare_on_startup:
        reasons.append("--checkpoint-prepare-on-startup")
    # bf16 atomics sum the expert partials, and the kernel variants follow the
    # batch size.
    if envs.VLLM_BATCH_INVARIANT:
        reasons.append("VLLM_BATCH_INVARIANT=1")
    # The shared FlashInfer CuTeDSL weight preparation would add per-die weight
    # copies the kernels do not read, and may free w13 / w2.
    if envs.VLLM_USE_LOCALITY_DOMAINS:
        reasons.append("VLLM_USE_LOCALITY_DOMAINS=1")
    # A routing simulation without router logits hands the kernels expert ids,
    # which may repeat in a token; the tables of small batches count an expert
    # once per token.
    from vllm.model_executor.layers.fused_moe.router.routing_simulator_router import (
        RoutingSimulator,
    )

    if (strategy := envs.VLLM_MOE_ROUTING_SIMULATION_STRATEGY) and not (
        RoutingSimulator.get_strategy(strategy).supports_monolithic_logits
    ):
        reasons.append(f"VLLM_MOE_ROUTING_SIMULATION_STRATEGY={strategy}")
    if capability is None:
        reasons.append("no CUDA device capability (needs SM100 or SM103)")
    elif (capability.major, capability.minor) not in SUPPORTED_CAPABILITIES:
        reasons.append(
            f"device capability {capability.major}.{capability.minor} "
            "(needs SM100 or SM103)"
        )
    # Last: it resolves the model class and builds the quantization config.
    if (
        qwen4_exp
        and not (auto and reasons)
        and (reason := _routed_experts_quant_reason(vllm_config)) is not None
    ):
        reasons.append(reason)
    return reasons


def _unsupported_reasons(vllm_config: "VllmConfig", auto: bool) -> list[str]:
    # Every node of a multi-node deployment resolves its own config, and the
    # kernels dispatch and combine collectively: the decision may only read
    # the config and the device capability, which all EP ranks share.
    return qwen4_mega_moe_deployment_unsupported_reasons(
        vllm_config,
        current_platform.get_device_capability(),
        multi_node_nvlink=_is_gb200_gb300_or_vr200(),
        auto=auto,
    )


def maybe_select_qwen4_mega_moe(vllm_config: "VllmConfig") -> None:
    """Resolve `--moe-backend auto` to qwen4_mega_moe for a Qwen4Exp target
    that the megakernel runs, and keep the MTP draft of a qwen4_mega_moe
    target (automatic or explicit) off the megakernel."""
    kernel_config = vllm_config.kernel_config
    architectures = vllm_config.model_config.architectures or ()
    if not QWEN4_MEGA_MOE_ARCHITECTURES.intersection(architectures):
        return
    if kernel_config.moe_backend == "auto":
        reasons = _unsupported_reasons(vllm_config, auto=True)
        if reasons:
            logger.info_once(
                "moe_backend='auto': not using %s (%s).",
                QWEN4_MEGA_MOE,
                "; ".join(reasons),
            )
            return
        logger.info_once(
            "moe_backend='auto': using %s on DEP%d.",
            QWEN4_MEGA_MOE,
            vllm_config.parallel_config.data_parallel_size,
        )
        kernel_config.moe_backend = QWEN4_MEGA_MOE
    if kernel_config.moe_backend != QWEN4_MEGA_MOE:
        return
    # The megakernel runs only the target's routed experts; the MTP head
    # (FP8 experts) picks its own backend.
    speculative_config = vllm_config.speculative_config
    if speculative_config is not None and speculative_config.moe_backend is None:
        speculative_config.moe_backend = "auto"


def validate_qwen4_mega_moe_deployment(vllm_config: "VllmConfig") -> None:
    """Reject an explicit `--moe-backend qwen4_mega_moe` the megakernel cannot
    run, naming every unmet requirement."""
    reasons = _unsupported_reasons(vllm_config, auto=False)
    if reasons:
        raise ValueError(
            f"moe_backend={QWEN4_MEGA_MOE!r} does not support this deployment: "
            f"{'; '.join(reasons)}. It runs the routed experts of "
            "Qwen3.8-Flash-Next NVFP4 on SM100/SM103 with "
            "--data-parallel-size 2, 4 or 8, --tensor-parallel-size 1 and "
            "--enable-expert-parallel."
        )
