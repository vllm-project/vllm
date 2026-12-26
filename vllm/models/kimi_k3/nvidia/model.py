# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-K3 multimodal model implementation for vLLM."""

import math
import os
import re
from collections.abc import Hashable, Iterable
from typing import TYPE_CHECKING, Any, cast

import torch
from torch import nn

import vllm.envs as envs
from vllm.config import ParallelConfig, VllmConfig
from vllm.distributed import (
    get_ep_group,
    get_pp_group,
    get_tensor_model_parallel_world_size,
)
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.activation import SiluAndMul, SituAndMul
from vllm.model_executor.layers.fused_moe import (
    FusedMoEFactory,
    fused_moe_make_expert_params_mapping,
)
from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
    MEGA_MOE_MXFP4,
    MEGA_MOE_NVFP4,
    DeepGemmMegaMoEExperts,
    MegaMoEActivation,
)
from vllm.model_executor.layers.fused_moe.flashinfer_moe_ep import (
    kimi_k3_megamoe_enabled,
)
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import (
    fused_grouped_topk,
)
from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.gdn.kimi_gdn_linear_attn import (
    KimiGatedDeltaNetAttention as KimiLinearGatedDeltaNetAttention,
)
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.compressed_tensors import (
    compressed_tensors,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader,
    maybe_remap_kv_scale_name,
)
from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    HasInnerState,
    IsHybrid,
    MambaStateShapes,
    MixtureOfExperts,
    SupportsEagle3,
    SupportsEncoderCudaGraph,
    SupportsMultiModal,
    SupportsPP,
    SupportsQuant,
    SupportsReplaySSM,
)
from vllm.model_executor.models.kimi_k25 import KimiK25MediaPixelInputs
from vllm.model_executor.models.kimi_k25_vit import (
    KimiK25MultiModalProjector,
    MoonViT3dPretrainedModel,
    vision_tower_forward,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    WeightsMapper,
    init_vllm_registered_model,
    is_pp_missing_parameter,
    make_layers,
    maybe_prefix,
)
from vllm.model_executor.models.vision import is_vit_use_data_parallel
from vllm.models.common.ops.sequence_parallel import (
    sp_all_gather,
    sp_padding_mask,
    sp_reduce_scatter,
    sp_shard,
)
from vllm.models.kimi_k3.common.dsa_cache import packed_dsa_block_size
from vllm.models.kimi_k3.nvidia.dsa import KimiK3DSAAttention
from vllm.models.kimi_k3.nvidia.gqa_draft import GQADraftKVCacheGrouping
from vllm.models.kimi_k3.nvidia.kda import KimiK3DeltaAttention
from vllm.models.kimi_k3.nvidia.latent_moe_runner import (
    LatentMoERunner,
)
from vllm.models.kimi_k3.nvidia.low_latency_gemm import (
    enable_kimi_k3_low_latency_gemm,
)
from vllm.models.kimi_k3.nvidia.mla import MultiHeadLatentAttention
from vllm.models.kimi_k3.nvidia.ops import attn_res
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import NestedTensors
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.configs.kimi_k3 import KimiK3Config
from vllm.transformers_utils.configs.kimi_linear import KimiLinearConfig
from vllm.utils.math_utils import cdiv
from vllm.utils.multi_stream_utils import maybe_execute_in_parallel
from vllm.utils.torch_utils import aux_stream, is_meta_module

from ..common.mm_preprocess import (
    KimiK3DummyInputsBuilder,
    KimiK3MultiModalProcessor,
    KimiK3ProcessingInfo,
)
from .specialized_decode.runtime import specialized_decode_config

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.model_states.interface import ModelState

    from .specialized_decode.runtime.decode import SpecializedDecode

logger = init_logger(__name__)

# Token-count cutoff for overlapping the MoE router gate with the routed-expert
# down projection on a separate CUDA stream (latent MoE). At or below this many
# tokens the launch-bound decode path benefits from multi-stream overlap; above
# it the GEMMs saturate the device and the cross-stream sync is pure overhead,
# so it falls back to sequential.
_ROUTED_DOWN_PROJ_STREAM_TOKEN_THRESHOLD = 256

# KimiMoE._hybrid_ep before the layer's first forward has built it (or not).
_HYBRID_EP_UNBUILT = object()

# Token counts served by the fused shared gate_up + SiTU + latent down GEMM
# (VLLM_KIMI_K3_FRONT_SITU_GEMM). Below it cuBLAS picks split-K kernels for these
# shapes, so the stock path keeps its exact results there.
_FRONT_SITU_MIN_TOKENS = 256


# [Kimi K3] begin pf lane: PP-SPILL
# PP-SPILL (opt-in VLLM_K31_PP_MOE_SPILL): the env that moves the MoE / MLP half of
# a non-final PP stage's last layer to the next stage (KV-neutral PP stage rebalancing; Q1 at equal EPLB placement).
K31_PP_MOE_SPILL_ENV = "VLLM_K31_PP_MOE_SPILL"


def k31_pp_moe_spill_plan(
    spec: str | None,
    num_hidden_layers: int,
    pp_size: int,
    attn_res_block_size: int | None,
    pp_indices=None,
) -> dict[int, int]:
    """Parse and validate VLLM_K31_PP_MOE_SPILL -> {layer: home stage}.

    `spec` is a comma list of 0-indexed layer ids, each optionally `:<stage>` = the stage that runs its MoE / MLP
    half (it must be the layer's home stage + 1), e.g. "71:3,23:1" on the PP4 24,24,24,21 partition. Every layer
    must be the LAST layer of a non-final stage: its attention half (and its KV) stays on its home stage, its
    MoE / MLP half runs first on the next stage. Empty / unset -> {} (the stock model, byte for byte).
    `pp_indices(rank) -> (start, end)` defaults to vLLM's partition (VLLM_PP_LAYER_PARTITION aware).
    """
    if spec is None or not spec.strip():
        return {}
    if pp_size < 2:
        raise ValueError(f"{K31_PP_MOE_SPILL_ENV}={spec!r} needs pipeline parallelism (pp_size={pp_size})")
    if attn_res_block_size is None:
        raise NotImplementedError(f"{K31_PP_MOE_SPILL_ENV}: only the AttnRes (Kimi K3) residual stream is supported")
    if pp_indices is None:
        from vllm.distributed.utils import get_pp_indices

        def pp_indices(r):
            return get_pp_indices(num_hidden_layers, r, pp_size)

    ends = {pp_indices(r)[1] - 1: r for r in range(pp_size - 1)}   # last layer of each non-final stage -> stage
    plan: dict[int, int] = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        layer_s, _, dest_s = item.partition(":")
        try:
            layer = int(layer_s)
            dest = int(dest_s) if dest_s.strip() else None
        except ValueError as e:
            raise ValueError(f"{K31_PP_MOE_SPILL_ENV}: bad item {item!r} (want <layer>[:<stage>])") from e
        if layer not in ends:
            raise ValueError(
                f"{K31_PP_MOE_SPILL_ENV}: layer {layer} is not the last layer of a non-final PP stage "
                f"(stage ends {sorted(ends)})"
            )
        home = ends[layer]
        if dest is not None and dest != home + 1:
            raise ValueError(
                f"{K31_PP_MOE_SPILL_ENV}: layer {layer} lives on stage {home}; its MoE half can only move to "
                f"stage {home + 1}, not {dest}"
            )
        if layer in plan:
            raise ValueError(f"{K31_PP_MOE_SPILL_ENV}: layer {layer} listed twice")
        plan[layer] = home
    return plan


# [Kimi K3] end pf lane: PP-SPILL


def use_kimi_k3_sequence_parallel(vllm_config: VllmConfig) -> bool:
    """Select Kimi K3's model-level sequence parallel path.

    DeepGEMM MegaMoE requires distinct token shards on the TP/EP ranks, so it
    uses sequence parallelism with or without PP. Other MoE backends use it
    only for DP without PP.
    """
    parallel_config = vllm_config.parallel_config
    # The FlashInfer Kimi K3 MegaMoE (CuTeDSL backend, see kimi_k3_megamoe_enabled)
    # also takes sequence-parallel MoE inputs, like DeepGEMM MegaMoE.
    use_mega_moe = vllm_config.kernel_config.moe_backend == "deep_gemm_mega_moe" or (
        vllm_config.kernel_config.moe_backend == "flashinfer_moe_ep_cutedsl"
        and kimi_k3_megamoe_enabled()
    )
    return (
        parallel_config.enable_expert_parallel
        and parallel_config.tensor_parallel_size > 1
        and (
            use_mega_moe
            or (
                parallel_config.pipeline_parallel_size == 1
                and parallel_config.data_parallel_size > 1
            )
        )
    )


def shard_sequence_parallel_mlp(
    hidden_size: int,
    intermediate_size: int,
    use_sequence_parallel: bool,
    eligible: bool,
) -> bool:
    """Whether to TP-shard a sequence-parallel MLP instead of replicating it.

    Opt-in via `VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT`; see `KimiMLP` for
    the trade-off and `vllm.envs` for when it is worth enabling.
    """
    enabled = envs.VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT
    if not (use_sequence_parallel and eligible and enabled):
        return False
    tp_size = get_tensor_model_parallel_world_size()
    return (
        tp_size > 1 and intermediate_size % tp_size == 0 and hidden_size % tp_size == 0
    )


def dense_tp_under_hybrid() -> bool:
    """K31_HYB_DENSE0_TP (default on under VLLM_KIMI_K3_HYBRID_EP_MOE; =0 opts out): build
    the dense (layer-0) MLP TP-sharded instead of replicated under sequence parallel.
    The hybrid decode step runs it on all group rows + one TP all-reduce
    (`hybrid.run_dense`); stock SP steps take KimiMLP's all-gather / reduce-scatter
    path. Each rank then streams 1/tp of the 1.45 GB BF16 weight per step instead of
    all of it (front_dense0: in-step same-boot A-B, see the commit message).
    Only the dense MLP: the shared experts keep VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT,
    which would also turn off the hybrid TP-MoE path."""
    return envs.VLLM_KIMI_K3_HYBRID_EP_MOE and os.environ.get(
        "K31_HYB_DENSE0_TP", "1"
    ) == "1"


def can_shard_sequence_parallel_shared_expert(vllm_config: VllmConfig) -> bool:
    """Whether the active MoE backend preserves the SP shared-expert contract.

    MegaMoE invokes the shared expert directly. DeepEP v2 invokes it through
    `MoERunner`, but its EP combine returns the routed output in the local
    sequence-sharded layout, so the shared expert can use the same
    all-gather/partial-GEMM/reduce-scatter implementation.
    """
    return (
        vllm_config.kernel_config.moe_backend == "deep_gemm_mega_moe"
        or vllm_config.parallel_config.all2all_backend == "deepep_v2"
    )


def maybe_init_gemm_rs_ar(vllm_config: VllmConfig, use_sequence_parallel: bool) -> bool:
    # Both feature flags may be enabled; the worker's static SP topology binds
    # its singleton to exactly one mode.
    all_reduce = not use_sequence_parallel
    mode = "GEMM-AR" if all_reduce else "GEMM-RS"
    enabled = envs.VLLM_KIMI_K3_GEMM_AR if all_reduce else envs.VLLM_ENABLE_GEMM_RS
    if not enabled:
        return False

    # The kernel module pulls in cute_dsl, so import it only once the flag
    # asks for it.
    from vllm.model_executor.kernels.linear.cute_dsl.gemm_rs_ar import (
        maybe_init_gemm_rs_ar as maybe_init_shared_gemm_rs_ar,
    )

    config = vllm_config.model_config.hf_text_config
    if not maybe_init_shared_gemm_rs_ar(
        vllm_config, N=config.hidden_size, all_reduce=all_reduce
    ):
        return False
    flag = "VLLM_KIMI_K3_GEMM_AR" if all_reduce else "VLLM_ENABLE_GEMM_RS"
    logger.info_once("To disable %s, set %s=0.", mode, flag)
    return True


class KimiMLP(nn.Module):
    """Dense / shared-expert MLP, optionally TP-sharded under sequence parallel.

    Under sequence parallelism each rank owns a distinct slice of the tokens, so
    by default both projections are replicated (`disable_tp`) and the block
    needs no collective. That makes every rank stream the entire weight to serve
    its own token shard.

    With `VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT` the weights are TP-sharded
    instead. A rank then holds only a slice of the intermediate dim, so it
    cannot finish its own tokens alone: `forward` all-gathers the full token
    set, computes this rank's partial, and reduce-scatters. The reduce-scatter
    sums across TP and restores the sequence sharding in one collective, so the
    block still ends with one collective per direction.
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        use_sequence_parallel: bool = False,
        can_shard_sequence_parallel: bool = False,
        run_gemm_rs_ar: bool = False,
        prefix: str = "",
        activation_situ_beta: float | None = None,
        activation_situ_linear_beta: float | None = None,
        force_shard: bool = False,
    ) -> None:
        super().__init__()

        self.shard_sequence_parallel = shard_sequence_parallel_mlp(
            hidden_size,
            intermediate_size,
            use_sequence_parallel,
            can_shard_sequence_parallel,
        ) or (
            # K31_HYB_DENSE0_TP (front_dense0): the hybrid decode's dense MLP
            # TP-sharded at build (see `dense_tp_under_hybrid`).
            force_shard
            and use_sequence_parallel
            and get_tensor_model_parallel_world_size() > 1
            and intermediate_size % get_tensor_model_parallel_world_size() == 0
            and hidden_size % get_tensor_model_parallel_world_size() == 0
        )
        replicate = use_sequence_parallel and not self.shard_sequence_parallel
        if force_shard and self.shard_sequence_parallel:
            logger.info_once(
                "K31_HYB_DENSE0_TP on: dense MLP %s TP-sharded (tp %d)",
                prefix,
                get_tensor_model_parallel_world_size(),
            )

        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            disable_tp=replicate,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            # Sharded sequence parallel reduces via the reduce-scatter in
            # forward(), which also restores the sequence sharding.
            reduce_results=False if self.shard_sequence_parallel else reduce_results,
            disable_tp=replicate,
            prefix=f"{prefix}.down_proj",
        )
        self.gemm_rs_ar = None
        # RS requires sequence sharding; AR operates on replicated tokens.
        use_gemm_rs_ar = self.shard_sequence_parallel or (
            not use_sequence_parallel and reduce_results
        )
        if use_gemm_rs_ar and run_gemm_rs_ar:
            from vllm.model_executor.kernels.linear.cute_dsl.gemm_rs_ar import (
                get_gemm_rs_ar,
            )

            gemm_rs_ar = get_gemm_rs_ar()
            if gemm_rs_ar.can_run(self.down_proj):
                self.gemm_rs_ar = gemm_rs_ar
            else:
                gemm_rs_ar.warn_incompatible_projection()
        if hidden_act == "silu":
            self.act_fn = SiluAndMul()
        elif hidden_act == "situ":
            self.act_fn = SituAndMul(
                beta=activation_situ_beta or 1.0,
                linear_beta=activation_situ_linear_beta,
            )
        else:
            raise ValueError(
                f"Unsupported activation: {hidden_act}. "
                "Only silu and situ are supported."
            )

    def forward(self, x):
        if self.shard_sequence_parallel:
            # Each rank holds a weight shard but only its own tokens, so it
            # cannot finish those tokens alone: gather the full token set,
            # compute this rank's partial for all of them, then reduce-scatter,
            # which sums across TP and restores the sequence sharding.
            x = sp_all_gather(x)
        gate_up, _ = self.gate_up_proj(x)
        return self.down(self.act_fn(gate_up))

    def down(self, x):
        """The down projection of the activated intermediate (forward's tail)."""
        if self.gemm_rs_ar is not None and self.gemm_rs_ar.should_run(x):
            return self.gemm_rs_ar.apply(x, self.down_proj)

        x, _ = self.down_proj(x)
        if self.shard_sequence_parallel:
            x = sp_reduce_scatter(x)
        return x


class KimiRoutedOutputTransform(nn.Module):
    def __init__(
        self,
        norm: RMSNorm | None,
        up_proj: ReplicatedLinear,
    ) -> None:
        super().__init__()
        self.norm = norm
        self.up_proj = up_proj

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Project the routed latent back to the hidden dim.

        Args:
            hidden_states: Routed expert output in latent space.
            residual: Optional tensor of the up-projection's output shape to
                accumulate into. Unquantized projections fuse the addition
                into the GEMM epilogue.

        """
        if self.norm is not None:
            hidden_states = self.norm(hidden_states)
        if residual is not None and isinstance(
            self.up_proj.quant_method, UnquantizedLinearMethod
        ):
            return residual.addmm_(hidden_states, self.up_proj.weight.t())
        hidden_states, _ = self.up_proj(hidden_states)
        if residual is not None:
            return residual.add_(hidden_states)
        return hidden_states


def make_kimi_k3_mega_moe_expert_params_mapping(
    num_experts: int,
    *,
    nvfp4: bool = False,
    ckpt_scales: bool = False,
) -> list[tuple[str, str, int, str]]:
    mapping = []
    for expert_id in range(num_experts):
        for shard_id in ("w1", "w2", "w3"):
            param_prefix = "w13" if shard_id in ("w1", "w3") else "w2"
            for suffix in ("weight_packed", "weight_scale"):
                param_suffix = "weight" if suffix == "weight_packed" else suffix
                mapping.append(
                    (
                        f"experts.{param_prefix}_{param_suffix}",
                        f"experts.{expert_id}.{shard_id}.{suffix}",
                        expert_id,
                        shard_id,
                    )
                )
    if nvfp4:
        # NVFP4 MegaMoE: ModelOpt NVFP4 names. `.weight` also prefixes `.weight_scale_2`
        # (substring replacement keeps the suffix); w2 `input_scale` is the static L2
        # activation scale; w1/w3 `input_scale` are skipped in load_weights (the
        # NVFP4 MegaMoE dispatch uses per-token scales).
        for expert_id in range(num_experts):
            for shard_id in ("w1", "w2", "w3"):
                param_prefix = "w13" if shard_id in ("w1", "w3") else "w2"
                mapping.append(
                    (
                        f"experts.{param_prefix}_weight",
                        f"experts.{expert_id}.{shard_id}.weight",
                        expert_id,
                        shard_id,
                    )
                )
            mapping.append(
                (
                    "experts.w2_input_scale",
                    f"experts.{expert_id}.w2.input_scale",
                    expert_id,
                    "w2",
                )
            )
            if ckpt_scales:
                # Checkpoint scales: the static dispatch scale comes from w1/w3 `input_scale`.
                for shard_id in ("w1", "w3"):
                    mapping.append(
                        (
                            "experts.w13_input_scale",
                            f"experts.{expert_id}.{shard_id}.input_scale",
                            expert_id,
                            shard_id,
                        )
                    )
    return mapping


def mega_moe_expert_counts(
    num_experts: int,
    ep_size: int,
    parallel_config: ParallelConfig,
    register_with_eplb: bool,
) -> tuple[int, int, int]:
    """Redundant, physical and per-EP-rank expert counts of a MegaMoE layer.

    A layer the model registers with EPLB holds `num_redundant_experts` physical
    replicas beyond its logical experts; any other layer, such as the MTP
    block's, holds only the logical experts.
    """
    num_redundant_experts = (
        (parallel_config.eplb_config.num_redundant_experts or 0)
        if register_with_eplb
        else 0
    )
    num_physical_experts = num_experts + num_redundant_experts
    if num_physical_experts % ep_size != 0:
        raise ValueError(
            f"Kimi K3 physical experts {num_physical_experts} "
            f"(num_experts={num_experts} + num_redundant_experts="
            f"{num_redundant_experts}) must be divisible by EP size {ep_size}."
        )
    return num_redundant_experts, num_physical_experts, num_physical_experts // ep_size


def _mega_moe_experts_nvfp4(
    quant_config: QuantizationConfig | None, prefix: str
) -> bool:
    """Whether the routed experts at `prefix` run on the NVFP4 MegaMoE: the checkpoint's quant config
    lists them as NVFP4 (ModelOpt mixed precision). K31_NVFP4_MEGAMOE=1 / =0 overrides it."""
    env = os.environ.get("K31_NVFP4_MEGAMOE")
    if env is not None:
        return env == "1"
    resolve = getattr(quant_config, "_resolve_quant_algo", None)
    return resolve is not None and resolve(prefix) == "NVFP4"


def kimi_k3_mega_moe_load_flags(model: nn.Module) -> tuple[bool, bool]:
    """(NVFP4 routed experts, checkpoint input scales) of the model's MegaMoE layers."""
    experts = [
        m.experts for m in model.modules() if isinstance(m, KimiMoE) and m.use_mega_moe
    ]
    return (
        any(e.weight_format.uses_nvfp4_api for e in experts),
        any(e.ckpt_scales for e in experts),
    )


class KimiMoE(nn.Module):
    def __init__(
        self,
        config: KimiLinearConfig,
        vllm_config: VllmConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        layer_idx: int = 0,
        use_sequence_parallel: bool = False,
        run_gemm_rs_ar: bool = False,
        register_with_eplb: bool = False,
    ):
        super().__init__()
        hidden_size = config.hidden_size
        moe_intermediate_size = config.moe_intermediate_size
        num_experts = config.num_experts
        num_experts_per_token = config.num_experts_per_token
        assert moe_intermediate_size is not None
        assert num_experts is not None
        assert num_experts_per_token is not None
        moe_renormalize = config.moe_renormalize
        routed_expert_hidden_size = config.routed_expert_hidden_size
        self.use_latent_moe = routed_expert_hidden_size is not None
        self.moe_hidden_size = (
            routed_expert_hidden_size
            if routed_expert_hidden_size is not None
            else hidden_size
        )
        self.latent_moe_use_norm = config.latent_moe_use_norm
        self.tp_size = get_tensor_model_parallel_world_size()
        self.use_sequence_parallel = use_sequence_parallel
        self.routed_scaling_factor = config.routed_scaling_factor
        self.moe_renormalize = moe_renormalize
        self.use_grouped_topk = config.use_grouped_topk
        self.num_expert_group = config.num_expert_group
        self.topk_group = config.topk_group
        self.moe_router_activation_func = config.moe_router_activation_func
        self.num_shared_experts = config.num_shared_experts
        self.layer_idx = layer_idx
        self.use_mega_moe = (
            vllm_config.kernel_config.moe_backend == "deep_gemm_mega_moe"
        )
        if self.use_mega_moe and not vllm_config.parallel_config.enable_expert_parallel:
            raise NotImplementedError(
                "Kimi K3 MegaMoE requires expert parallel. Enable it with "
                "--enable-expert-parallel."
            )
        if self.use_mega_moe and config.hidden_act != "situ":
            raise ValueError("Kimi K3 MegaMoE requires SITU activation.")
        if self.use_mega_moe and not self.use_latent_moe:
            raise ValueError("Kimi K3 MegaMoE requires latent MoE projections.")
        if self.use_mega_moe and not self.use_grouped_topk:
            raise ValueError("Kimi K3 MegaMoE requires grouped top-k routing.")
        if self.use_mega_moe and (self.num_expert_group != 1 or self.topk_group != 1):
            raise NotImplementedError(
                "Kimi K3 MegaMoE currently requires one expert group."
            )
        self.padded_moe_intermediate_size = moe_intermediate_size
        min_moe_intermediate_per_partition = getattr(
            config, "min_moe_intermediate_per_partition", 256
        )
        # EXPERTS-32 (k31-gb300): K31_TP32_Q32=1 pads the TP32 shard (96 rows) to 128, not 256, so the
        # specialized decode runs the q32 experts engine (w13 256 rows, w2 K 128) instead of the TP16 engine on
        # a 512-row pad (2x the streamed bytes; 1-GPU exact D84 16.8 vs 19.9 us/call). Same math: pads are zero.
        import os as _os_q32

        if self.tp_size == 32 and _os_q32.environ.get("K31_TP32_Q32", "0") == "1":
            min_moe_intermediate_per_partition = 128
        if self.tp_size > 1 and not vllm_config.parallel_config.enable_expert_parallel:
            moe_intermediate_per_partition = moe_intermediate_size // self.tp_size
            if moe_intermediate_per_partition < min_moe_intermediate_per_partition:
                self.padded_moe_intermediate_size = (
                    min_moe_intermediate_per_partition * self.tp_size
                )
        activation_situ_beta = (
            config.activation_situ_beta if config.hidden_act == "situ" else None
        )
        activation_situ_linear_beta = (
            config.activation_situ_linear_beta if config.hidden_act == "situ" else None
        )

        # Route with fp32 logits for numerically stable expert selection.
        self.gate = GateLinear(
            input_size=hidden_size,
            output_size=num_experts,
            bias=False,
            out_dtype=torch.float32,
            prefix=f"{prefix}.gate",
        )

        self.gate.e_score_correction_bias = nn.Parameter(
            torch.empty(num_experts, dtype=torch.float32)
        )

        if self.num_shared_experts is not None:
            shared_intermediate_size = moe_intermediate_size * self.num_shared_experts
            self.shared_experts = KimiMLP(
                hidden_size=config.hidden_size,
                intermediate_size=shared_intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                # MegaMoE adds the shared output locally, so without sequence
                # parallelism (PP > 1) the TP-sharded partials must be reduced.
                reduce_results=self.use_mega_moe and not use_sequence_parallel,
                use_sequence_parallel=use_sequence_parallel,
                # MegaMoE calls the shared expert directly. DeepEP v2 hands it
                # to MoERunner, but preserves the local SP output layout needed
                # by the sharded shared-expert path.
                can_shard_sequence_parallel=can_shard_sequence_parallel_shared_expert(
                    vllm_config
                ),
                run_gemm_rs_ar=run_gemm_rs_ar,
                prefix=f"{prefix}.shared_experts",
                activation_situ_beta=activation_situ_beta,
                activation_situ_linear_beta=activation_situ_linear_beta,
            )
        else:
            self.shared_experts = None

        self.routed_expert_down_proj: ReplicatedLinear | None
        self.routed_expert_norm: RMSNorm | None
        self.routed_expert_up_proj: ReplicatedLinear | None
        self.routed_output_transform: KimiRoutedOutputTransform | None
        if self.use_latent_moe:
            self.routed_expert_down_proj = ReplicatedLinear(
                hidden_size,
                self.moe_hidden_size,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.routed_expert_down_proj",
            )
            self.routed_expert_norm = (
                RMSNorm(self.moe_hidden_size, eps=config.rms_norm_eps)
                if self.latent_moe_use_norm
                else None
            )
            # Replicated up-proj: the full weight lives on every rank and
            # produces the full hidden dim locally. This lets LatentMoERunner
            # fuse the latent and shared reductions into a single all-reduce
            # (concat the two partials, reduce once), then run the up-proj and
            # shared add locally with no further collective.
            self.routed_expert_up_proj = ReplicatedLinear(
                self.moe_hidden_size,
                hidden_size,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.routed_expert_up_proj",
            )

            self.routed_output_transform = KimiRoutedOutputTransform(
                self.routed_expert_norm, self.routed_expert_up_proj
            )
            # Auxiliary CUDA stream to overlap the router gate with the routed
            # down projection on decode-sized batches (gated by
            # _ROUTED_DOWN_PROJ_STREAM_TOKEN_THRESHOLD).
            self._down_proj_stream: torch.cuda.Stream | None = aux_stream()
            self._down_proj_events = (torch.cuda.Event(), torch.cuda.Event())
        else:
            self.routed_expert_down_proj = None
            self.routed_expert_norm = None
            self.routed_expert_up_proj = None
            self.routed_output_transform = None

        # Whether the model registers this layer with EPLB (the main model's MegaMoE
        # layers under --enable-eplb). The router keeps choosing logical experts;
        # MegaMoE maps them to physical replicas through its EPLB state (identity
        # without EPLB).
        self.registers_with_eplb = register_with_eplb and self.use_mega_moe
        # The hybrid DEP MoE schedule: a DepMoe or None once the first forward
        # has decided (_hybrid_ep_layer).
        self._hybrid_ep: Any = _HYBRID_EP_UNBUILT

        if self.use_mega_moe:
            ep_group = get_ep_group()
            ep_size = ep_group.world_size
            ep_rank = ep_group.rank_in_group
            self.n_routed_experts = num_experts
            self.n_logical_experts = num_experts
            self.n_shared_experts = self.num_shared_experts or 0
            (
                self.n_redundant_experts,
                self.n_physical_experts,
                num_local_experts,
            ) = mega_moe_expert_counts(
                num_experts,
                ep_size,
                vllm_config.parallel_config,
                self.registers_with_eplb,
            )
            self.n_local_physical_experts = num_local_experts
            max_num_tokens = vllm_config.scheduler_config.max_num_batched_tokens
            if use_sequence_parallel:
                # The layer only sees this rank's shard of the batch.
                max_num_tokens = cdiv(max_num_tokens, self.tp_size)
            self.experts = DeepGemmMegaMoEExperts(
                vllm_config,
                max_num_tokens=max_num_tokens,
                num_experts=self.n_physical_experts,
                num_local_experts=num_local_experts,
                experts_start_idx=ep_rank * num_local_experts,
                num_logical_experts=num_experts,
                top_k=num_experts_per_token,
                hidden_size=self.moe_hidden_size,
                intermediate_size=self.padded_moe_intermediate_size,
                activation=MegaMoEActivation(
                    "situ",
                    alpha=activation_situ_beta or 1.0,
                    beta=activation_situ_linear_beta or 0.0,
                ),
                weight_format=(
                    MEGA_MOE_NVFP4
                    if _mega_moe_experts_nvfp4(quant_config, f"{prefix}.experts")
                    else MEGA_MOE_MXFP4
                ),
                prefix=f"{prefix}.experts",
            )
        else:
            # With `--enable-eplb`, register the stock MoE runner (e.g. the
            # FlashInfer MoE-EP backends) with EPLB too, so the rebalancer covers
            # these layers (K31_EPLB_FI=0 leaves them unregistered).
            parallel_config = vllm_config.parallel_config
            self.eplb_fi = (
                parallel_config.enable_eplb
                and os.environ.get("K31_EPLB_FI", "1") == "1"
            )
            n_redundant = (
                parallel_config.eplb_config.num_redundant_experts or 0
                if self.eplb_fi
                else 0
            )
            if self.eplb_fi:
                self.n_routed_experts = num_experts
                self.n_logical_experts = num_experts
                self.n_shared_experts = self.num_shared_experts or 0
                self.n_redundant_experts = n_redundant
                self.n_physical_experts = num_experts + n_redundant
                self.n_local_physical_experts = (
                    self.n_physical_experts // get_ep_group().world_size
                )
            self.experts = FusedMoEFactory(
                enable_eplb=self.eplb_fi,
                num_redundant_experts=n_redundant,
                shared_experts=self.shared_experts,
                num_experts=num_experts,
                top_k=num_experts_per_token,
                hidden_size=self.moe_hidden_size,
                intermediate_size=self.padded_moe_intermediate_size,
                intermediate_size_unpadded=moe_intermediate_size,
                activation=config.hidden_act,
                activation_situ_beta=activation_situ_beta,
                activation_situ_linear_beta=activation_situ_linear_beta,
                renormalize=moe_renormalize,
                quant_config=quant_config,
                use_grouped_topk=config.use_grouped_topk,
                num_expert_group=config.num_expert_group,
                topk_group=config.topk_group,
                prefix=f"{prefix}.experts",
                scoring_func=config.moe_router_activation_func,
                e_score_correction_bias=self.gate.e_score_correction_bias,
                routed_scaling_factor=self.routed_scaling_factor,
                # Down projection runs outside MoERunner so it can overlap the
                # router gate on the aux stream (see forward()); the original
                # hidden states are passed to forward() as shared_experts_input
                # so shared experts still see the untransformed input.
                routed_input_transform=None,
                routed_output_transform=self.routed_output_transform,
                is_sequence_parallel=use_sequence_parallel,
                skip_padding=True,
                runner_cls=LatentMoERunner if self.use_latent_moe else None,
            )
        if self.padded_moe_intermediate_size != moe_intermediate_size:
            # Zero what a direct reload zero-fills at begin (weights and scales,
            # whatever their names), so a cold start matches a reload.
            for param in self.experts.routed_experts.parameters(recurse=False):
                if getattr(param, "fill_on_reload", False):
                    param.data.zero_()

    def _route(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Router logits, or for MegaMoE the grouped top-k (weights, ids)."""
        router_logits, _ = self.gate(hidden_states)
        if not self.use_mega_moe:
            return router_logits, None
        # K31_PF_RTOPK (default ON with K31P_POOL_ROLE=prefill)
        out = self._k31_pf_rtopk(router_logits)
        if out is not None:
            return out
        return fused_grouped_topk(
            hidden_states=hidden_states,
            gating_output=router_logits,
            topk=self.experts.top_k,
            renormalize=self.moe_renormalize,
            e_score_correction_bias=self.gate.e_score_correction_bias.data,
            num_expert_group=self.num_expert_group,
            topk_group=self.topk_group,
            scoring_func=self.moe_router_activation_func,
            routed_scaling_factor=self.routed_scaling_factor,
        )

    # [Kimi K3] begin pf lane: K31_PF_RTOPK
    def _k31_pf_rtopk(self, router_logits: torch.Tensor):
        """PF-K3 opt-in K31_PF_RTOPK=1: the MegaMoE router top-k (896 experts, top-16, sigmoid) through K10's
        kernel (one 128-thread CTA per row; bitwise vs fused_grouped_topk for rows with >= 16 finite scores, K10
        test suite + PF-K3 eab1 at 8192 rows) at >= K31_PF_RTOPK_MIN rows: 18.4 vs 28.0 mJ per 8192-row call at the
        cap. Only the (weights, ids) outputs are used: the route-stage outputs go to a 1-element scratch (stride 0).
        The extension is built and run once eagerly before any use under graph capture; else the stock op."""
        st = getattr(self, "_k31_rtopk_state", None)
        if st is None:
            st = False
            from vllm.k31_pool import prefill_default  # int-39: default ON for prefill pools; K31_PF_RTOPK=0 off

            if prefill_default("K31_PF_RTOPK"):
                from vllm.model_executor.layers.fused_moe import k31_k10_topk as k10

                bias = self.gate.e_score_correction_bias
                if (k10.supported(router_logits.shape[-1], self.experts.top_k, self.moe_router_activation_func,
                                  self.num_expert_group, self.topk_group)
                        and bias is not None and bias.dtype == torch.float32):
                    st = [k10, int(os.environ.get("K31_PF_RTOPK_MIN", "256")), False, None]
            self._k31_rtopk_state = st
        if st is False:
            return None
        k10, min_rows, warm, scratch = st
        n = router_logits.shape[0]
        if (n < min_rows or router_logits.dtype != torch.float32 or not router_logits.is_contiguous()):
            return None
        if not warm:
            if torch.cuda.is_current_stream_capturing():
                return None
            k10.warmup()
            st[2] = True
            st[3] = (torch.empty(1, 1, dtype=torch.long, device=router_logits.device),
                     torch.empty(1, 1, dtype=torch.float32, device=router_logits.device))
            logger.info_once("K31_PF_RTOPK on: MegaMoE router top-k via the K10 kernel (>= %d rows)", min_rows)
        idx_s, wt_s = st[3]
        return k10.topk_route(router_logits, self.gate.e_score_correction_bias.data, self.moe_renormalize,
                              float(self.routed_scaling_factor), idx_s.expand(n, 16), wt_s.expand(n, 16))

    # [Kimi K3] end pf lane: K31_PF_RTOPK

    def _maybe_overlap_router_and_down_proj(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Compute the routed-expert down projection alongside the router,
        overlapping them on separate CUDA streams when latent MoE is enabled.

        The router gate and the down projection both read `hidden_states`, so
        the gate runs on the default stream and the down projection on the aux
        stream, joined via `maybe_execute_in_parallel`. For MegaMoE the
        grouped top-k selection consumes only the gate logits, so it also runs
        on the default stream and overlaps the down projection.

        Returns:
            `(routed_hidden_states, router_output, topk_ids)`.
            `routed_hidden_states` is the down-projected latent (or the
            original `hidden_states` when latent MoE is disabled). For MegaMoE
            `router_output` holds the grouped top-k weights and `topk_ids`
            the selected experts; otherwise `router_output` holds the raw gate
            logits and `topk_ids` is `None`.

        """
        _router = self._route

        down_proj = self.routed_expert_down_proj
        if down_proj is None:
            router_output, topk_ids = _router(hidden_states)
            return hidden_states, router_output, topk_ids
        num_tokens = hidden_states.shape[0]
        (router_output, topk_ids), (routed_hidden_states, _) = (
            maybe_execute_in_parallel(
                lambda: _router(hidden_states),
                lambda: down_proj(hidden_states),
                self._down_proj_events[0],
                self._down_proj_events[1],
                self._down_proj_stream
                if num_tokens <= _ROUTED_DOWN_PROJ_STREAM_TOKEN_THRESHOLD
                else None,
            )
        )
        return routed_hidden_states, router_output, topk_ids

    def _hybrid_ep_layer(self):
        """The DEP MoE schedule (EpMoeLayer: one split-K GEMM over the packed [shared
        gate_up | latent down] weight, router and shared expert on a side stream beside
        it and MegaMoE) for a sequence-parallel MegaMoE layer with a replicated shared
        expert (hybrid decode: TP attention, a few tokens per rank, every rank streams
        the whole shared + latent weights). Built on first use; None if not eligible."""
        if self._hybrid_ep is not _HYBRID_EP_UNBUILT:
            return self._hybrid_ep
        from .specialized_decode.cutedsl.moe.ep.layer import FRONT_MAX
        from .specialized_decode.runtime.dep import DepMoe, dep_moe_supported

        se = self.shared_experts
        eligible = (
            envs.VLLM_KIMI_K3_HYBRID_EP_MOE
            and se is not None
            and self.use_sequence_parallel
            and self.tp_size > 1
            # Before dep_moe_supported, which reads the latent down weight's dtype.
            and self.routed_expert_down_proj is not None
            and dep_moe_supported(self)
            and not se.shard_sequence_parallel
            and se.gemm_rs_ar is None
            # Every weight DepMoe reads directly must be unquantized BF16.
            and all(
                isinstance(w := getattr(linear, "weight", None), torch.Tensor)
                and w.dtype == torch.bfloat16
                for linear in (
                    self.gate,
                    se.gate_up_proj,
                    se.down_proj,
                    self.routed_expert_down_proj,
                    self.routed_expert_up_proj,
                )
            )
        )
        ep = None
        if eligible:
            side = self._down_proj_stream or torch.cuda.Stream()
            ep = DepMoe(self, list(range(1, FRONT_MAX + 1)), side, front_gemm=True)
            logger.info_once(
                "Kimi K3 hybrid decode: MegaMoE layers run the DEP EpMoeLayer schedule"
            )
        self._hybrid_ep = ep
        return ep

    def _front_situ_gemm(self):
        """One SM100 GEMM for the shared expert's gate_up with its SiTU-and-mul
        epilogue and the latent down projection (VLLM_KIMI_K3_FRONT_SITU_GEMM), for
        a MegaMoE layer whose BF16 shared expert runs on this rank's tokens. Returns
        `x -> (act, latent)`, or None if not eligible. Built on first use."""
        front = self.__dict__.get("_front_situ", 0)
        if front != 0:
            return front
        se = self.shared_experts
        down = self.routed_expert_down_proj
        front = None
        if (
            self.use_mega_moe
            and se is not None
            and down is not None
            and not se.shard_sequence_parallel
            and isinstance(se.act_fn, SituAndMul)
            and current_platform.is_device_capability_family(100)
            and all(
                isinstance(m.quant_method, UnquantizedLinearMethod)
                and m.weight.dtype == torch.bfloat16
                and m.weight.is_contiguous()
                for m in (se.gate_up_proj, down)
            )
        ):
            from .ops.cute_dsl.front_situ_gemm import compile_front_situ_gemm

            w_gu, w_lat = se.gate_up_proj.weight, down.weight
            inter, latent = w_gu.shape[0] // 2, w_lat.shape[0]
            kernel = compile_front_situ_gemm(
                inter,
                w_gu.shape[1],
                latent,
                beta=se.act_fn.beta,
                linear_beta=se.act_fn.linear_beta,
            )

            def front(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                act = x.new_empty(x.shape[0], inter)
                latent_x = x.new_empty(x.shape[0], latent)
                kernel(x, w_gu, w_lat, act, latent_x)
                return act, latent_x

            logger.info_once(
                "Kimi K3 MegaMoE layers: fused shared gate_up SiTU + latent down "
                "GEMM from %d tokens",
                _FRONT_SITU_MIN_TOKENS,
            )
        self.__dict__["_front_situ"] = front
        return front

    def _mega_moe_shared_forward(self, x: torch.Tensor, qa=None) -> torch.Tensor:
        """Shared expert of the MegaMoE path. With VLLM_KIMI_K3_PREFILL_SHARED_GU,
        the MXFP8 gate_up GEMM, SiTU-and-mul and the down projection's activation
        quantization run as one kernel (k31_gu_situ), switched on by the first eager
        call once its probe is bitwise equal to the stock module. It interleaves the
        gate_up weight in place, so a graph captured first keeps the stock path.
        `qa`: x's MXFP8 copy from the post-attention AttnRes epilogue
        (K31_PF_ATTNRES), bitwise the quantizer's output, used instead of
        quantizing x again."""
        se = self.shared_experts
        fused = self.__dict__.get("_shared_gu", 0)
        if fused == 0:
            if (
                not envs.VLLM_KIMI_K3_PREFILL_SHARED_GU
                or torch.cuda.is_current_stream_capturing()
            ):
                fused = None
            else:
                from vllm.model_executor.layers.fused_moe import k31_gu_situ

                fused = k31_gu_situ.shared_forward if k31_gu_situ.enable(se) else None
            self.__dict__["_shared_gu"] = fused
        if qa is not None:
            # K31_PF_ATTNRES (PF-K2).
            if fused is not None:
                return fused(se, x, qa)
            gate_up, _ = se.gate_up_proj(qa)
            return se.down(se.act_fn(gate_up))
        return se(x) if fused is None else fused(se, x)

    # begin/end attnres lane: K31_PF_ATTNRES (PF-K2).
    def _k31_shared_takes_q(self, num_tokens: int) -> bool:
        """Whether forward() at this row count reaches _mega_moe_shared_forward
        (K31_PF_ATTNRES post-attention fusion): MegaMoE with a shared expert, not
        served by the hybrid EP layer, not the front SiTU GEMM path."""
        if not self.use_mega_moe or self.shared_experts is None:
            return False
        ep = self._hybrid_ep_layer()
        if ep is not None and ep.serves(num_tokens):
            return False
        return not (
            num_tokens >= _FRONT_SITU_MIN_TOKENS
            and envs.VLLM_KIMI_K3_FRONT_SITU_GEMM
            and self._front_situ_gemm() is not None
        )

    def _k31_take_ar_qa(self, x: torch.Tensor):
        """The MXFP8 copy of x the post-attention AttnRes stashed for this
        forward (K31_PF_ATTNRES), or None. Always cleared, so never reused."""
        st = self.__dict__.pop("_k31_ar_qa", None)
        if st is None or st[0] != x.data_ptr() or st[1].orig_shape[0] != x.shape[0]:
            return None
        return st[1]

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        num_tokens, hidden_size = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_size)
        k31_ar_qa = (
            self._k31_take_ar_qa(hidden_states)
            if "_k31_ar_qa" in self.__dict__
            else None
        )
        ep = self._hybrid_ep_layer() if self.use_mega_moe else None
        if ep is not None and ep.serves(num_tokens):
            return ep.run(hidden_states)
        front = (
            self._front_situ_gemm()
            if self.use_mega_moe
            and num_tokens >= _FRONT_SITU_MIN_TOKENS
            and envs.VLLM_KIMI_K3_FRONT_SITU_GEMM
            else None
        )
        if front is not None:
            assert self.routed_output_transform is not None
            # Router, then one GEMM for the shared gate_up (SiTU-and-mul epilogue)
            # and the latent down projection; the shared down projection follows
            # the routed experts as in the stock order.
            router_output, topk_ids = self._route(hidden_states)
            act, routed_hidden_states = front(hidden_states.contiguous())
            final_hidden_states = self.experts(
                routed_hidden_states, router_output, topk_ids
            )
            final_hidden_states = self.routed_output_transform(
                final_hidden_states, residual=self.shared_experts.down(act)
            )
            return final_hidden_states.view(num_tokens, hidden_size)
        # Overlap the gate with the routed down projection; the returned hidden
        # states are already down-projected. Keep the original ``hidden_states``
        # for the shared experts.
        routed_hidden_states, router_output, topk_ids = (
            self._maybe_overlap_router_and_down_proj(hidden_states)
        )
        if self.use_mega_moe:
            assert self.routed_output_transform is not None
            assert topk_ids is not None
            # The shared expert reads the un-projected hidden states, so it
            # stays outside the latent-space MegaMoE launch.
            final_hidden_states = self.experts(
                routed_hidden_states, router_output, topk_ids
            )
            # The shared output is folded into the up-projection GEMM's beta-add
            # epilogue, so combining the two branches costs no extra kernel.
            shared_output = (
                self._mega_moe_shared_forward(hidden_states, k31_ar_qa)
                if self.shared_experts is not None
                else None
            )
            final_hidden_states = self.routed_output_transform(
                final_hidden_states, residual=shared_output
            )
        else:
            # Routed experts consume the down-projected latent; shared experts
            # (inside MoERunner) get the original hidden states via
            # shared_experts_input.
            final_hidden_states = self.experts(
                hidden_states=routed_hidden_states,
                router_logits=router_output,
                shared_experts_input=hidden_states,
            )
        return final_hidden_states.view(num_tokens, hidden_size)


class KimiDecoderLayer(nn.Module):
    def __init__(
        self,
        config: KimiLinearConfig,
        vllm_config: VllmConfig,
        prefix: str = "",
        aux_stream: torch.cuda.Stream | None = None,
        run_gemm_rs_ar: bool = False,
        topk_indices_buffer: torch.Tensor | None = None,
        register_with_eplb: bool = False,
        k31_part: str = "full",
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.layer_idx = int(prefix.rsplit(".", 1)[1])
        # PP-SPILL (VLLM_K31_PP_MOE_SPILL): "attn" = only the
        # attention half (pre-attention AttnRes + attention; the owner stage, which
        # keeps the KV), "mlp" = only the MoE / MLP half (post-attention AttnRes +
        # MLP; the next stage: no attention module, so no KV spec). The missing
        # half's modules are PPMissingLayer, so its checkpoint tensors skip through
        # is_pp_missing_parameter. "full" = the stock layer.
        assert k31_part in ("full", "attn", "mlp"), k31_part
        self.k31_part = k31_part
        build_attn = k31_part != "mlp"
        build_mlp = k31_part != "attn"

        self.is_moe = config.is_moe
        layer_idx = self.layer_idx
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        self.is_moe_layer = (
            self.is_moe
            and config.num_experts is not None
            and layer_idx >= config.first_k_dense_replace
            and layer_idx % config.moe_layer_freq == 0
        )

        self.use_sequence_parallel = use_kimi_k3_sequence_parallel(vllm_config)
        if not build_attn:
            # PP-SPILL "mlp": the attention half runs on the previous stage.
            self.self_attn = PPMissingLayer()
        elif config.is_kda_layer(layer_idx):
            kda_config = config.linear_attn_config
            assert kda_config is not None
            # This class also serves standalone Kimi-Linear through the model
            # registry. Only Kimi-K3's full-rank gate uses the private KDA path.
            if kda_config.get("use_full_rank_gate", False):
                self.self_attn = KimiK3DeltaAttention(
                    config,
                    vllm_config,
                    prefix=f"{prefix}.self_attn",
                    aux_stream=aux_stream,
                    run_gemm_rs_ar=run_gemm_rs_ar,
                )
            else:
                self.self_attn = KimiLinearGatedDeltaNetAttention(
                    config,
                    vllm_config,
                    prefix=f"{prefix}.self_attn",
                )
        else:
            qk_nope_head_dim = config.qk_nope_head_dim
            qk_rope_head_dim = config.qk_rope_head_dim
            v_head_dim = config.v_head_dim
            kv_lora_rank = config.kv_lora_rank
            mla_use_nope = config.mla_use_nope
            assert qk_nope_head_dim is not None
            assert qk_rope_head_dim is not None
            assert v_head_dim is not None
            assert kv_lora_rank is not None
            assert mla_use_nope, "Kimi-K3 MLA (MultiHeadLatentAttention) is NoPE-only"
            if config.is_dsa_layer(layer_idx):
                self.self_attn = KimiK3DSAAttention(
                    config=config,
                    hidden_size=self.hidden_size,
                    num_heads=config.num_attention_heads,
                    qk_nope_head_dim=qk_nope_head_dim,
                    qk_rope_head_dim=qk_rope_head_dim,
                    v_head_dim=v_head_dim,
                    q_lora_rank=config.q_lora_rank,
                    kv_lora_rank=kv_lora_rank,
                    cache_config=cache_config,
                    quant_config=quant_config,
                    prefix=f"{prefix}.self_attn",
                    topk_indices_buffer=topk_indices_buffer,
                    aux_stream=aux_stream,
                )
            # q_lora_rank may be None (Kimi-Linear): the MLA layer then uses an
            # uncompressed q_proj instead of the fused q-LoRA front-end.
            else:
                self.self_attn = MultiHeadLatentAttention(
                    config=config,
                    hidden_size=self.hidden_size,
                    num_heads=config.num_attention_heads,
                    qk_nope_head_dim=qk_nope_head_dim,
                    qk_rope_head_dim=qk_rope_head_dim,
                    v_head_dim=v_head_dim,
                    q_lora_rank=config.q_lora_rank,
                    kv_lora_rank=kv_lora_rank,
                    use_output_gate=bool(config.mla_use_output_gate),
                    cache_config=cache_config,
                    quant_config=quant_config,
                    prefix=f"{prefix}.self_attn",
                    aux_stream=aux_stream,
                    run_gemm_rs_ar=run_gemm_rs_ar,
                )

        if self.use_sequence_parallel and build_attn:
            self.self_attn.o_proj.reduce_results = False

        if not build_mlp:
            # PP-SPILL "attn": the MoE / MLP half runs on the next stage (no
            # experts, no EPLB registration here).
            if self.is_moe_layer:
                self.block_sparse_moe = PPMissingLayer()
            self.mlp = PPMissingLayer()
        elif self.is_moe_layer:
            self.block_sparse_moe = KimiMoE(
                config=config,
                vllm_config=vllm_config,
                quant_config=quant_config,
                prefix=f"{prefix}.block_sparse_moe",
                layer_idx=layer_idx,
                use_sequence_parallel=self.use_sequence_parallel,
                run_gemm_rs_ar=run_gemm_rs_ar,
                register_with_eplb=register_with_eplb,
            )
            self.mlp = self.block_sparse_moe
        else:
            self.mlp = KimiMLP(
                hidden_size=self.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
                use_sequence_parallel=self.use_sequence_parallel,
                can_shard_sequence_parallel=True,
                run_gemm_rs_ar=run_gemm_rs_ar,
                activation_situ_beta=config.activation_situ_beta,
                activation_situ_linear_beta=config.activation_situ_linear_beta,
                force_shard=dense_tp_under_hybrid(),
            )
        self.input_layernorm = (
            RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            if build_attn
            else PPMissingLayer()
        )
        self.post_attention_layernorm = (
            RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            if build_mlp
            else PPMissingLayer()
        )

        attn_res_block_size = config.attn_res_block_size
        self.use_attn_res = attn_res_block_size is not None
        if self.use_attn_res:
            assert attn_res_block_size is not None
            self.attn_res_block_size = attn_res_block_size
            self.is_block_write_layer = layer_idx % self.attn_res_block_size == 0
            self.block_write_idx = layer_idx // self.attn_res_block_size
            self.prev_valid_blocks = cdiv(layer_idx, self.attn_res_block_size)
            self.self_attention_res_norm = (
                RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
                if build_attn
                else PPMissingLayer()
            )
            self.mlp_res_norm = (
                RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
                if build_mlp
                else PPMissingLayer()
            )
            self.self_attention_res_proj = (
                ReplicatedLinear(
                    config.hidden_size,
                    1,
                    bias=False,
                    quant_config=None,
                    prefix=f"{prefix}.self_attention_res_proj",
                )
                if build_attn
                else PPMissingLayer()
            )
            self.mlp_res_proj = (
                ReplicatedLinear(
                    config.hidden_size,
                    1,
                    bias=False,
                    quant_config=None,
                    prefix=f"{prefix}.mlp_res_proj",
                )
                if build_mlp
                else PPMissingLayer()
            )

    def _run_self_attn(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        return self.self_attn(
            hidden_states=hidden_states,
            positions=positions,
        )

    def _pre_attn_norm(
        self,
        hidden_states: torch.Tensor | None,
        residual: torch.Tensor | None,
        prefix_sum: torch.Tensor | None,
        k31_q: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        if not self.use_attn_res:
            assert hidden_states is not None
            if residual is None:
                residual = hidden_states
                hidden_states = self.input_layernorm(hidden_states)
            else:
                hidden_states, residual = self.input_layernorm(hidden_states, residual)
            return hidden_states, prefix_sum, residual

        assert prefix_sum is not None
        assert residual is not None
        if k31_q and self._k31_ar_on("pre", prefix_sum.shape[0]):
            # K31_PF_ATTNRES (PF-K2): the KDA in_proj consumes
            # the AttnRes output as MXFP8 straight from the AttnRes kernel's
            # epilogue (no BF16 output, no separate quantizer); bitwise to the
            # stock pair. Only forward() / forward_attn_half() ask for it.
            r = self._k31_ar_fused(
                prefix_sum,
                hidden_states,
                residual,
                self.self_attention_res_norm,
                self.self_attention_res_proj,
                self.input_layernorm,
                self.prev_valid_blocks,
                self.block_write_idx if self.is_block_write_layer else -1,
                False,
                self.self_attn.in_proj_qkvgfab,
            )
            if r is not None:
                return r[1], prefix_sum, residual
        hidden_states = attn_res(
            prefix_sum,
            hidden_states,
            residual,
            self.self_attention_res_norm.weight,
            self.self_attention_res_proj.weight.squeeze(0),
            self.input_layernorm.weight,
            num_blocks=self.prev_valid_blocks,
            block_write_idx=(self.block_write_idx if self.is_block_write_layer else -1),
            eps=self.self_attention_res_norm.variance_epsilon,
            output_norm_eps=self.input_layernorm.variance_epsilon,
        )
        return hidden_states, prefix_sum, residual

    # begin attnres lane: K31_PF_ATTNRES (PF-K2).
    def _k31_ar_on(self, which: str, num_tokens: int) -> bool:
        """K31_PF_ATTNRES: whether this layer's pre-attention ("pre": a KDA
        layer whose in_proj takes a pre-quantized MXFP8 activation) or
        post-attention ("post": a MegaMoE layer whose shared expert gate_up
        takes one) AttnRes call runs with the fused MXFP8 epilogue at this row
        count."""
        d = self.__dict__.get("_k31_ar")
        if d is None:
            from vllm.models.kimi_k3.nvidia.ops import k31_attnres_q

            d = {"pre": False, "post": False}
            if (
                self.use_attn_res
                and not self.use_sequence_parallel
                and k31_attnres_q.enabled()
            ):
                from vllm.model_executor.layers.fusion.quant_activation import (
                    get_input_quant_key,
                )
                from vllm.model_executor.layers.quantization.utils.quant_utils import (
                    kMxfp8Dynamic,
                )

                lin = getattr(self.self_attn, "in_proj_qkvgfab", None)
                d["pre"] = (
                    isinstance(self.self_attn, KimiK3DeltaAttention)
                    and lin is not None
                    and get_input_quant_key(lin) == kMxfp8Dynamic
                )
                se = getattr(self.mlp, "shared_experts", None)
                d["post"] = (
                    isinstance(self.mlp, KimiMoE)
                    and self.mlp.use_mega_moe
                    and se is not None
                    and hasattr(se, "gate_up_proj")
                    and not getattr(se, "shard_sequence_parallel", False)
                    and get_input_quant_key(se.gate_up_proj) == kMxfp8Dynamic
                )
                logger.info_once(
                    "K31_PF_ATTNRES: fused AttnRes + MXFP8 epilogue for the KDA "
                    "in_proj (pre) / MegaMoE shared gate_up (post) inputs"
                )
            self.__dict__["_k31_ar"] = d
        if not d[which]:
            return False
        from vllm.models.kimi_k3.nvidia.ops import k31_attnres_q

        if num_tokens < k31_attnres_q.MIN_TOKENS:
            return False
        if which == "pre":
            # Keep the stock BF16 input where the KDA forward would take its
            # captured projection-overlap path (it needs the BF16 activation).
            return not (
                num_tokens <= getattr(self.self_attn, "_projection_overlap_max_tokens", 0)
                and torch.cuda.is_current_stream_capturing()
            )
        return self.mlp._k31_shared_takes_q(num_tokens)

    def _k31_ar_fused(
        self,
        prefix,
        delta,
        blocks,
        res_norm,
        res_proj,
        out_norm,
        num_blocks,
        block_write_idx,
        write_bf16,
        consumer,
    ):
        """The fused AttnRes + MXFP8 call when its variant passed the bitwise
        probe: (BF16 output or None, QuantizedActivation for `consumer`);
        None -> the caller runs the stock op."""
        from vllm.model_executor.layers.fusion.quant_activation import (
            QuantizedActivation,
            get_input_quant_key,
        )
        from vllm.models.kimi_k3.nvidia.ops import k31_attnres_q

        if not k31_attnres_q.supported(
            prefix, delta, blocks, num_blocks, block_write_idx
        ):
            # Non-dense / out-of-range inputs: the stock op (Triton fallback).
            return None
        eps = res_norm.variance_epsilon
        out_eps = out_norm.variance_epsilon
        if not k31_attnres_q.ready(
            num_blocks,
            delta is not None,
            block_write_idx,
            write_bf16,
            eps,
            out_eps,
            prefix.device,
        ):
            return None
        out, q, sf = k31_attnres_q.attn_res_mxfp8(
            prefix,
            delta,
            blocks,
            res_norm.weight,
            res_proj.weight.squeeze(0),
            out_norm.weight,
            num_blocks,
            block_write_idx,
            eps,
            out_eps,
            write_bf16,
        )
        qa = QuantizedActivation(
            data=q,
            scale=sf,
            orig_dtype=prefix.dtype,
            orig_shape=prefix.shape,
            quant_key=get_input_quant_key(consumer),
        )
        return out, qa

    # end attnres lane
    def _post_attn_norm(
        self,
        hidden_states: torch.Tensor | None,
        residual: torch.Tensor,
        prefix_sum: torch.Tensor | None,
        k31_q: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        if not self.use_attn_res:
            hidden_states, residual = self.post_attention_layernorm(
                hidden_states, residual
            )
            return hidden_states, prefix_sum, residual

        assert prefix_sum is not None
        if hidden_states is None:
            # PP-SPILL "mlp": the previous stage ran the attention half and folded
            # its output into prefix_sum (bf16 add at the PP boundary = this
            # kernel's in-place prefix update, bitwise), or restarted the prefix at
            # it (block-write layer): AttnRes over prefix_sum as is.
            prefix_delta = None
        elif self.is_block_write_layer:
            prefix_sum = hidden_states
            prefix_delta = None
        else:
            prefix_delta = hidden_states
        mlp_valid_blocks = self.prev_valid_blocks + self.is_block_write_layer
        if k31_q and self._k31_ar_on("post", prefix_sum.shape[0]):
            # K31_PF_ATTNRES (PF-K2): BF16 output (router /
            # MegaMoE) plus the shared expert's MXFP8 gate_up input from the
            # same kernel; handed to the MoE block for this forward only
            # (KimiMoE._k31_take_ar_qa pops it).
            r = self._k31_ar_fused(
                prefix_sum,
                prefix_delta,
                residual,
                self.mlp_res_norm,
                self.mlp_res_proj,
                self.post_attention_layernorm,
                mlp_valid_blocks,
                -1,
                True,
                self.mlp.shared_experts.gate_up_proj,
            )
            if r is not None:
                self.mlp.__dict__["_k31_ar_qa"] = (r[0].data_ptr(), r[1])
                return r[0], prefix_sum, residual
        hidden_states = attn_res(
            prefix_sum,
            prefix_delta,
            residual,
            self.mlp_res_norm.weight,
            self.mlp_res_proj.weight.squeeze(0),
            self.post_attention_layernorm.weight,
            num_blocks=mlp_valid_blocks,
            block_write_idx=-1,
            eps=self.mlp_res_norm.variance_epsilon,
            output_norm_eps=self.post_attention_layernorm.variance_epsilon,
        )
        return hidden_states, prefix_sum, residual

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor | None,
        residual: torch.Tensor | None,
        prefix_sum: torch.Tensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        hidden_states, prefix_sum, residual = self._pre_attn_norm(
            hidden_states, residual, prefix_sum, k31_q=True
        )
        assert hidden_states is not None

        M = None
        if self.use_sequence_parallel:
            M = positions.shape[0]
            gather_quantized = getattr(self.self_attn, "sp_all_gather_quantized", None)
            gathered = (
                gather_quantized(hidden_states, M)
                if gather_quantized is not None
                else None
            )
            if gathered is not None:
                hidden_states = gathered
            else:
                hidden_states = sp_all_gather(hidden_states)
                # Remove SP padding before attention.
                hidden_states = hidden_states[:M]

        # Attention.
        hidden_states = self._run_self_attn(positions, hidden_states)

        # GEMM-RS returns the local sequence shard; standard O-proj preserves M.
        if self.use_sequence_parallel and hidden_states.shape[0] == M:
            # Add SP padding if needed, and then perform reduce scatter.
            hidden_states = sp_reduce_scatter(hidden_states)

        hidden_states, prefix_sum, residual = self._post_attn_norm(
            hidden_states, residual, prefix_sum, k31_q=True
        )

        # MoE/MLP.
        hidden_states = self.mlp(hidden_states)
        return hidden_states, prefix_sum, residual

    # PP-SPILL halves.
    def forward_attn_half(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor | None,
        residual: torch.Tensor,
        prefix_sum: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
        """PP-SPILL owner stage (k31_part "attn"): pre-attention AttnRes +
        attention only, the same ops as forward(). Returns (pending delta or None,
        prefix_sum, residual) with _post_attn_norm's prefix semantics: a
        block-write layer restarts the prefix at the attention output (delta
        None); any other layer leaves the attention output as the pending delta,
        which the PP boundary folds into prefix_sum."""
        assert self.use_attn_res and not self.use_sequence_parallel
        hidden_states, prefix_sum, residual = self._pre_attn_norm(
            hidden_states, residual, prefix_sum, k31_q=True
        )
        hidden_states = self._run_self_attn(positions, hidden_states)
        if self.is_block_write_layer:
            return None, hidden_states, residual
        return hidden_states, prefix_sum, residual

    def forward_mlp_half(
        self,
        residual: torch.Tensor,
        prefix_sum: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """PP-SPILL receiving stage (k31_part "mlp"): post-attention AttnRes over
        the received prefix (the previous stage already folded this layer's
        attention output into it) + the MoE / MLP. Returns (MLP output = the
        pending delta for the next layer, prefix_sum, residual), as forward()
        does."""
        assert self.use_attn_res and not self.use_sequence_parallel
        hidden_states, prefix_sum, residual = self._post_attn_norm(
            None, residual, prefix_sum, k31_q=True
        )
        hidden_states = self.mlp(hidden_states)
        return hidden_states, prefix_sum, residual


# (param_name, shard_name, shard_id) for the merged DSA wkv_index.
_DSA_STACKED_PARAMS_MAPPING = [
    (".self_attn.dsa_indexer.wkv_index.", ".self_attn.indexer.wk.", 0),
    (".self_attn.dsa_indexer.wkv_index.", ".self_attn.indexer.weights_proj.", 1),
]

# DSA indexer weight rename mapping. Specific rules must come before the
# generic ".self_attn.indexer." rule: the loop breaks on the first match.
_DSA_RENAME_PARAMS_MAPPING = [
    (".self_attn.dsa_indexer.wq_index.", ".self_attn.indexer.wq_b."),
    (".self_attn.dsa_indexer.k_index_norm.", ".self_attn.indexer.k_norm."),
    # Generic fallback for already-nested indexer names
    (".self_attn.dsa_indexer.", ".self_attn.indexer."),
]


class KimiLinearModel(nn.Module, EagleModelMixin, SupportsQuant):
    packed_modules_mapping = {
        "gate_up_proj": ["gate_proj", "up_proj"],
        "in_proj_qkvgfab": ["q_proj", "k_proj", "v_proj", "b_proj", "f_a_proj"],
        "conv1d": ["q_conv1d", "k_conv1d", "v_conv1d"],
        "fused_qkv_a_proj": ["q_a_proj", "kv_a_proj_with_mqa"],
        "fused_qkv_a_g_proj": ["q_a_proj", "kv_a_proj_with_mqa", "g_proj"],
    }

    supports_aux_hidden_states_over_pp = True
    # PP-SPILL defaults (set per stage in __init__; class-level for
    # instances built without it, e.g. tests).
    _k31_spill_plan: dict[int, int] = {}
    _k31_spill_out: int | None = None
    _k31_spill_in: int | None = None

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()

        config = vllm_config.model_config.hf_text_config
        self.config = config
        self.attn_res_block_size: int | None = config.attn_res_block_size
        self.use_attn_res = self.attn_res_block_size is not None
        parallel_config = vllm_config.parallel_config
        self.use_sequence_parallel = use_kimi_k3_sequence_parallel(vllm_config)
        if self.use_sequence_parallel:
            logger.info_once(
                "Kimi K3 model-level sequence parallelism is enabled.",
                scope="global",
            )

        self.vocab_size = config.vocab_size

        # GEMM-RS/AR uses NCCL symmetric-memory multicast, which requires all
        # TP ranks to belong to one NVLink domain.
        self.run_gemm_rs_ar = maybe_init_gemm_rs_ar(
            vllm_config, self.use_sequence_parallel
        )

        if get_pp_group().is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                prefix=f"{prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = PPMissingLayer()

        # Aux stream for overlapping the MLA g_proj output-gate GEMM with the
        # attention front-end; created at the model level and threaded into
        # each attention layer.
        aux_stream = torch.cuda.Stream()

        # Single model-level top-k buffer shared by all DSA layers.
        # [max_num_batched_tokens + dcp_kg_slack, index_topk] int32.
        self.topk_indices_buffer: torch.Tensor | None = None
        if config.dsa_config is not None and any(
            config.is_dsa_layer(layer_idx)
            for layer_idx in range(config.num_hidden_layers)
        ):
            topk_buffer_device = "cuda" if torch.cuda.is_available() else "cpu"
            # In allgather_k mode prefill rows are padded to ceil(P/W) per
            # rank, so the all-gathered output takes num_decode_tokens +
            # W*ceil(P/W) rows, at most W-1 more than num_actual_tokens.
            dcp_kg_slack = (
                parallel_config.decode_context_parallel_size - 1
                if parallel_config.decode_context_parallel_size > 1
                else 0
            )
            self.topk_indices_buffer = torch.empty(
                (
                    vllm_config.scheduler_config.max_num_batched_tokens + dcp_kg_slack,
                    config.dsa_config.index_topk,
                ),
                dtype=torch.int32,
                device=topk_buffer_device,
            )

        # PP-SPILL (opt-in VLLM_K31_PP_MOE_SPILL): {layer: home
        # stage}. This stage's last layer may run attention only (_k31_spill_out);
        # the previous stage's last layer may run its MoE / MLP half here first
        # (_k31_spill_in). start_layer / end_layer, the PP tensors and every KV
        # spec stay as stock.
        pp_group = get_pp_group()
        self._k31_spill_plan = k31_pp_moe_spill_plan(
            os.environ.get(K31_PP_MOE_SPILL_ENV),
            config.num_hidden_layers,
            pp_group.world_size,
            self.attn_res_block_size,
        )
        self._k31_spill_out = None
        self._k31_spill_in = None
        for spill_layer, home in self._k31_spill_plan.items():
            if home == pp_group.rank_in_group:
                self._k31_spill_out = spill_layer
            elif home + 1 == pp_group.rank_in_group:
                self._k31_spill_in = spill_layer

        def get_layer(prefix: str, k31_part: str | None = None):
            if k31_part is None:
                idx = int(prefix.rsplit(".", 1)[1])
                k31_part = "attn" if idx == self._k31_spill_out else "full"
            return KimiDecoderLayer(
                config,
                vllm_config,
                prefix,
                aux_stream=aux_stream,
                run_gemm_rs_ar=self.run_gemm_rs_ar,
                topk_indices_buffer=self.topk_indices_buffer,
                register_with_eplb=vllm_config.parallel_config.enable_eplb,
                k31_part=k31_part,
            )

        # The spilled-in MoE half is built first, so modules keep layer order on
        # this stage.
        spill_in_layer = (
            get_layer(f"{prefix}.layers.{self._k31_spill_in}", "mlp")
            if self._k31_spill_in is not None
            else None
        )
        from . import compressed_scales

        use_scales = not self._k31_spill_plan and compressed_scales.enabled(vllm_config)
        with compressed_scales.construction(use_scales) as pool:
            self.start_layer, self.end_layer, self.layers = make_layers(
                config.num_hidden_layers,
                get_layer,
                prefix=f"{prefix}.layers",
            )
        self._compressed_scale_device = pool.finish(self.layers) if pool else None
        if spill_in_layer is not None:
            assert self._k31_spill_in == self.start_layer - 1, (
                self._k31_spill_in,
                self.start_layer,
            )
            assert isinstance(self.layers[self._k31_spill_in], PPMissingLayer)
            from vllm.model_executor.offloader import get_offloader

            self.layers[self._k31_spill_in] = get_offloader().wrap_modules(
                m for m in (spill_in_layer,)
            )[0]
        if self._k31_spill_out is not None:
            assert self._k31_spill_out == self.end_layer - 1, (
                self._k31_spill_out,
                self.end_layer,
            )
        if self._k31_spill_plan:
            logger.info(
                "PP-SPILL %s=%s: stage %d of %d, layers [%d, %d): attention-only "
                "last layer %s, MoE half of layer %s first",
                K31_PP_MOE_SPILL_ENV,
                os.environ.get(K31_PP_MOE_SPILL_ENV),
                pp_group.rank_in_group,
                pp_group.world_size,
                self.start_layer,
                self.end_layer,
                self._k31_spill_out,
                self._k31_spill_in,
            )

        if config.dsa_config is not None:
            # A DSA layer silently built as dense MLA would be invisible in
            # outputs; check the wiring matches dsa_config.
            n_dsa_built = sum(
                isinstance(layer.self_attn, KimiK3DSAAttention)
                for layer in self.layers[self.start_layer : self.end_layer]
            )
            n_dsa_expected = sum(
                config.is_dsa_layer(layer_idx)
                for layer_idx in range(self.start_layer, self.end_layer)
            )
            assert n_dsa_built == n_dsa_expected, (
                f"DSA wiring broken: built {n_dsa_built} DSA attention layers "
                f"but dsa_config expects {n_dsa_expected}."
            )

        self.num_attn_res_blocks = (
            cdiv(self.end_layer, self.attn_res_block_size)
            if self.attn_res_block_size is not None
            else 0
        )

        if get_pp_group().is_last_rank:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            if self.use_attn_res:
                self.output_attn_res_norm = RMSNorm(
                    config.hidden_size, eps=config.rms_norm_eps
                )
                self.output_attn_res_proj = ReplicatedLinear(
                    config.hidden_size,
                    1,
                    bias=False,
                    quant_config=None,
                    prefix=f"{prefix}.output_attn_res_proj",
                )
        else:
            self.norm = PPMissingLayer()
            if self.use_attn_res:
                self.output_attn_res_norm = PPMissingLayer()
                self.output_attn_res_proj = PPMissingLayer()

        world_size = get_tensor_model_parallel_world_size()
        assert config.num_attention_heads % world_size == 0, (
            "num_attention_heads must be divisible by world_size"
        )

    def make_empty_intermediate_tensors(
        self,
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> IntermediateTensors:
        # With sequence parallelism, each TP rank receives its own rows.
        rows = batch_size
        if self.use_sequence_parallel:
            rows = cdiv(batch_size, get_tensor_model_parallel_world_size())
        residual_shape: tuple[int, ...] = (rows, self.config.hidden_size)
        if self.use_attn_res:
            assert self.attn_res_block_size is not None
            residual_shape = (
                rows,
                cdiv(self.start_layer, self.attn_res_block_size),
                self.config.hidden_size,
            )
        return IntermediateTensors(
            {
                "hidden_states": torch.zeros(
                    (rows, self.config.hidden_size), dtype=dtype, device=device
                ),
                "residual": torch.zeros(residual_shape, dtype=dtype, device=device),
            }
        )

    def _set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        super()._set_aux_hidden_state_layers(layers)
        bad = [L for L in self._k31_spill_plan if L + 1 in self.aux_hidden_state_layers]
        if bad:
            # PP-SPILL: the output of a spilled layer only exists on
            # the next stage, after this stage's aux capture point.
            raise ValueError(
                f"{K31_PP_MOE_SPILL_ENV}: layers {bad} feed auxiliary hidden-state "
                f"layers {self.aux_hidden_state_layers}; spill a different layer"
            )
        if self.use_attn_res and self._aux_attn_res_stream:
            pp = get_pp_group()
            if not pp.is_last_rank and self.end_layer in self.aux_hidden_state_layers:
                raise ValueError(
                    f"Auxiliary layer {self.end_layer} cannot end a non-final PP "
                    "stage when VLLM_KIMI_K3_AUX_ATTN_RES_STREAM=1"
                )
        if self.use_attn_res:
            logger.info_once(
                "Kimi-K3 aux hidden capture: layers=%s mode=%s "
                "(VLLM_KIMI_K3_AUX_ATTN_RES_STREAM=%d)",
                self.aux_hidden_state_layers,
                "attn_res_stream" if self._aux_attn_res_stream else "prefix_only",
                int(self._aux_attn_res_stream),
            )

    @property
    def _aux_attn_res_stream(self) -> bool:
        return envs.VLLM_KIMI_K3_AUX_ATTN_RES_STREAM

    def _capture_aux_hidden_stream(
        self,
        layer_idx: int,
        prefix_sum: torch.Tensor,
        pending_mlp_out: torch.Tensor | None,
        block_residual: torch.Tensor,
    ) -> torch.Tensor:
        """Return the AttnRes stream after `layer_idx`."""
        prefix = prefix_sum if pending_mlp_out is None else prefix_sum + pending_mlp_out
        if not (self._aux_attn_res_stream and self.use_attn_res):
            return prefix

        if layer_idx + 1 < self.end_layer:
            consumer = self.layers[layer_idx + 1]
            score_norm = consumer.self_attention_res_norm
            score_proj = consumer.self_attention_res_proj
            num_blocks = consumer.prev_valid_blocks
        elif get_pp_group().is_last_rank:
            score_norm = self.output_attn_res_norm
            score_proj = self.output_attn_res_proj
            num_blocks = self.num_attn_res_blocks
        else:
            raise RuntimeError("Auxiliary AttnRes capture crossed a PP boundary")

        return attn_res(
            prefix,
            None,
            block_residual,
            score_norm.weight,
            score_proj.weight.squeeze(0),
            None,
            num_blocks=num_blocks,
            block_write_idx=-1,
            eps=score_norm.variance_epsilon,
            output_norm_eps=0.0,
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_input_ids(input_ids)
            residual = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]
        assert hidden_states is not None

        full_num_tokens = positions.shape[0]
        if self.use_sequence_parallel:
            if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
                forward_context = get_forward_context()
                forward_context.is_padding = sp_padding_mask(
                    forward_context.is_padding, positions
                )
            if get_pp_group().is_first_rank:
                hidden_states = sp_shard(hidden_states)
                assert residual is None

        # sharded aux hidden states when sp is enabled
        aux_hidden_states: list[torch.Tensor] = []
        if (
            get_pp_group().is_first_rank
            and self.start_layer in self.aux_hidden_state_layers
        ):
            if self.use_attn_res or residual is None:
                aux_hidden_states.append(hidden_states)
            else:
                aux_hidden_states.append(hidden_states + residual)

        prefix_sum = None
        if self.use_attn_res:
            block_residual = hidden_states.new_empty(
                hidden_states.size(0),
                self.num_attn_res_blocks,
                hidden_states.size(1),
            )
            if residual is not None:
                block_residual[:, : residual.size(1), :].copy_(residual)
            prefix_sum = hidden_states
            hidden_states = None
            residual = block_residual

        spill_out = self._k31_spill_out
        if self._k31_spill_in is not None:
            # PP-SPILL: the previous stage's last layer ran attention
            # only and sent prefix_sum with its attention output folded in; its
            # MoE / MLP half runs here before this stage's first layer.
            assert (
                hidden_states is None and prefix_sum is not None and residual is not None
            )
            hidden_states, prefix_sum, residual = self.layers[
                self._k31_spill_in
            ].forward_mlp_half(residual, prefix_sum)

        for layer_idx, layer in enumerate(
            self.layers[self.start_layer : self.end_layer],
            start=self.start_layer,
        ):
            if layer_idx == spill_out:
                # PP-SPILL: attention half only; the next stage runs the MoE half.
                hidden_states, prefix_sum, residual = layer.forward_attn_half(
                    positions, hidden_states, residual, prefix_sum
                )
                continue
            hidden_states, prefix_sum, residual = layer(
                positions=positions,
                hidden_states=hidden_states,
                prefix_sum=prefix_sum,
                residual=residual,
            )
            if (layer_idx + 1) in self.aux_hidden_state_layers:
                if self.use_attn_res:
                    assert prefix_sum is not None
                    assert residual is not None
                    aux_hidden_state = self._capture_aux_hidden_stream(
                        layer_idx, prefix_sum, hidden_states, residual
                    )
                else:
                    assert residual is not None
                    aux_hidden_state = hidden_states + residual

                aux_hidden_states.append(aux_hidden_state)

        assert hidden_states is not None or spill_out is not None
        assert residual is not None
        if not get_pp_group().is_last_rank:
            if prefix_sum is not None:
                # PP-SPILL: a spilled block-write layer restarted the prefix at its
                # attention output (delta None).
                hidden_states = (
                    prefix_sum if hidden_states is None else hidden_states + prefix_sum
                )
            if self.use_sequence_parallel and aux_hidden_states:
                # The runner hands earlier stages' aux hidden states to the
                # speculator as received, so they cross stages unsharded.
                packed_aux = sp_all_gather(torch.cat(aux_hidden_states, dim=-1))
                aux_hidden_states = list(
                    packed_aux[:full_num_tokens].split(hidden_states.shape[-1], dim=-1)
                )
            return IntermediateTensors(
                {
                    "hidden_states": hidden_states,
                    "residual": residual,
                    **self.pack_local_aux_hidden_states(aux_hidden_states),
                }
            )

        if self.use_attn_res:
            assert prefix_sum is not None
            hidden_states = attn_res(
                prefix_sum,
                hidden_states,
                residual,
                self.output_attn_res_norm.weight,
                self.output_attn_res_proj.weight.squeeze(0),
                None,
                num_blocks=self.num_attn_res_blocks,
                block_write_idx=-1,
                eps=self.output_attn_res_norm.variance_epsilon,
                output_norm_eps=0.0,
            )
        else:
            hidden_states = hidden_states + residual

        if self.use_sequence_parallel:
            if aux_hidden_states:
                hidden_size = hidden_states.shape[-1]
                packed_hidden_states = torch.cat(
                    [hidden_states, *aux_hidden_states], dim=-1
                )
                packed_hidden_states = sp_all_gather(packed_hidden_states)
                packed_hidden_states = packed_hidden_states[:full_num_tokens]
                hidden_states, *aux_hidden_states = packed_hidden_states.split(
                    hidden_size, dim=-1
                )
            else:
                hidden_states = sp_all_gather(hidden_states)
                hidden_states = hidden_states[:full_num_tokens]

        # NOTE: the final norm is applied in compute_logits instead of here, so
        # the MTP draft model receives the pre-norm hidden states.
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states

    def load_weights(
        self,
        weights: Iterable[
            tuple[str, torch.Tensor] | tuple[str, torch.Tensor, dict[str, Any]]
        ],
    ) -> set[str]:
        kda_config = self.config.linear_attn_config
        use_full_rank_gate = bool(
            kda_config and kda_config.get("use_full_rank_gate", False)
        )
        beta_shard_id = 5 if use_full_rank_gate else 3
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            (".in_proj_qkvgfab", ".q_proj", 0),
            (".in_proj_qkvgfab", ".k_proj", 1),
            (".in_proj_qkvgfab", ".v_proj", 2),
            (".in_proj_qkvgfab", ".b_proj", beta_shard_id),
            (".in_proj_qkvgfab", ".f_a_proj", 4),
            (".conv1d", ".q_conv1d", 0),
            (".conv1d", ".k_conv1d", 1),
            (".conv1d", ".v_conv1d", 2),
            (".gate_up_proj", ".gate_proj", 0),
            (".gate_up_proj", ".up_proj", 1),
        ]
        if use_full_rank_gate:
            stacked_params_mapping.append((".in_proj_qkvgfab", ".g_proj", 3))
        if getattr(self.config, "q_lora_rank", None) is not None:
            if self.config.mla_use_output_gate:
                stacked_params_mapping += [
                    (".fused_qkv_a_g_proj", ".q_a_proj", 0),
                    (".fused_qkv_a_g_proj", ".kv_a_proj_with_mqa", 1),
                    (".fused_qkv_a_g_proj", ".g_proj", 2),
                ]
            else:
                stacked_params_mapping += [
                    (".fused_qkv_a_proj", ".q_a_proj", 0),
                    (".fused_qkv_a_proj", ".kv_a_proj_with_mqa", 1),
                ]
            if self.config.dsa_config is not None and self.config.mla_use_output_gate:
                # DSA layers have no fused_qkv_a_g_proj param; fall back to
                # the plain fused_qkv_a_proj mapping.
                stacked_params_mapping += [
                    (".fused_qkv_a_proj", ".q_a_proj", 0),
                    (".fused_qkv_a_proj", ".kv_a_proj_with_mqa", 1),
                ]
        if self.config.dsa_config is not None:
            stacked_params_mapping += _DSA_STACKED_PARAMS_MAPPING
        use_mega_moe = any(
            module.use_mega_moe
            for module in self.modules()
            if isinstance(module, KimiMoE)
        )
        mega_nvfp4, mega_ckpt_scales = kimi_k3_mega_moe_load_flags(self)
        if self.config.is_moe and use_mega_moe:
            expert_params_mapping = make_kimi_k3_mega_moe_expert_params_mapping(
                self.config.num_experts, nvfp4=mega_nvfp4, ckpt_scales=mega_ckpt_scales
            )
        elif self.config.is_moe:
            # Params for weights, fp8 weight scales, fp8 activation scales
            # (param_name, weight_name, expert_id, shard_id)
            # With EPLB on these layers (eplb_fi), physical replicas load their
            # logical expert's weights.
            fi_moe = next(
                (
                    m
                    for m in self.modules()
                    if isinstance(m, KimiMoE) and getattr(m, "eplb_fi", False)
                ),
                None,
            )
            expert_params_mapping = fused_moe_make_expert_params_mapping(
                self,
                ckpt_gate_proj_name="w1",
                ckpt_down_proj_name="w2",
                ckpt_up_proj_name="w3",
                num_experts=self.config.num_experts,
                num_redundant_experts=(
                    fi_moe.n_redundant_experts if fi_moe is not None else 0
                ),
            )
        else:
            expert_params_mapping = []
        params_dict = dict(self.named_parameters())

        # Under the MXFP4 quant interface the routed experts register unpacked
        # params (``w13_weight``), while the compressed-tensors checkpoint names
        # them ``.weight_packed``. Rebind so the expert mapping resolves; scales
        # already share the ``.weight_scale`` suffix.
        experts_unpacked = not use_mega_moe and not any(
            n.endswith("w13_weight_packed") for n in params_dict
        )
        loaded_params: set[str] = set()
        for args in weights:
            name, loaded_weight = args[0], args[1]
            kwargs: dict[str, Any] = args[2] if len(args) > 2 else {}
            if "rotary_emb.inv_freq" in name:
                continue
            if (
                mega_nvfp4
                and not mega_ckpt_scales
                and ".experts." in name
                and (
                    name.endswith(".w1.input_scale") or name.endswith(".w3.input_scale")
                )
            ):
                continue  # not used by the NVFP4 MegaMoE (per-token dispatch scales)
            if experts_unpacked and name.endswith(".weight_packed"):
                name = name.replace(".weight_packed", ".weight")

            spec_layer = get_spec_layer_idx_from_weight_name(self.config, name)
            if spec_layer is not None:
                continue  # skip spec decode layers for main model
            if _SMOKE_TRUNCATED_LAYERS:
                # Numerics smokes (VLLM_K31_SMOKE_TRUNCATED_LAYERS=1) build the
                # first num_hidden_layers layers of the real checkpoint.
                m = _LAYER_IDX_RE.search(name)
                if m and int(m.group(1)) >= self.config.num_hidden_layers:
                    continue
            if "rotary_emb.cos_cached" in name or "rotary_emb.sin_cached" in name:
                # Models trained using ColossalAI may include these tensors in
                # the checkpoint. Skip them.
                continue
            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                # We have mlp.experts[0].gate_proj in the checkpoint.
                # Since we handle the experts below in expert_params_mapping,
                # we need to skip here BEFORE we update the name, otherwise
                # name will be updated to mlp.experts[0].gate_up_proj, which
                # will then be updated below in expert_params_mapping
                # for mlp.experts[0].gate_gate_up_proj, which breaks load.
                if ("mlp.experts." in name) and name not in params_dict:
                    continue
                name_mapped = name.replace(weight_name, param_name)
                # Packed projections are only present on compatible layers.
                if name_mapped not in params_dict:
                    continue
                name = name_mapped
                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue
                if is_pp_missing_parameter(name, self):
                    continue
                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                for (
                    expert_param_name,
                    expert_weight_name,
                    expert_id,
                    expert_shard_id,
                ) in expert_params_mapping:
                    if expert_weight_name not in name:
                        continue
                    name = name.replace(expert_weight_name, expert_param_name)
                    if is_pp_missing_parameter(name, self):
                        continue
                    param = params_dict[name]
                    weight_loader = param.weight_loader
                    weight_loader(
                        param,
                        loaded_weight,
                        name,
                        expert_id=expert_id,
                        shard_id=expert_shard_id,
                    )
                    break
                else:
                    # Rename indexer checkpoint names into the module tree
                    # before the param lookup below.
                    if self.config.dsa_config is not None:
                        for param_name, weight_name in _DSA_RENAME_PARAMS_MAPPING:
                            if weight_name in name:
                                name = name.replace(weight_name, param_name)
                                break
                    # Skip loading extra bias for GPTQ models.
                    if (
                        name.endswith(".bias")
                        and name not in params_dict
                        and not self.config.is_linear_attn
                    ):  # noqa: E501
                        continue
                    # Remapping the name of FP8 kv-scale.
                    remapped_name = maybe_remap_kv_scale_name(name, params_dict)
                    if remapped_name is None:
                        continue
                    name = remapped_name
                    if is_pp_missing_parameter(name, self):
                        continue

                    param = params_dict[name]
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight, **kwargs)
            loaded_params.add(name)
        return loaded_params


class KimiLinearForCausalLM(
    nn.Module,
    HasInnerState,
    SupportsPP,
    MixtureOfExperts,
    IsHybrid,
    SupportsEagle3,
    SupportsReplaySSM,
):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        self.model_config = vllm_config.model_config
        self.vllm_config = vllm_config
        self.config = self.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.quant_config = quant_config
        self.model = KimiLinearModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                self.config.vocab_size,
                self.config.hidden_size,
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        else:
            self.lm_head = PPMissingLayer()
        enable_kimi_k3_low_latency_gemm(self, self.model_config.dtype)
        # --- K31_PK7_LMHEAD ---------------------------------------
        # Opt-in K31_PK7_LMHEAD=1: the lm_head on PK7 (persistent K7 pair core, weight
        # re-laid out in place to tile-contiguous; bitwise vs the stock head). The
        # DSpark drafter shares this module. See cutedsl/gemm/k7_head.py.
        if os.environ.get("K31_PK7_LMHEAD", "0") == "1" and get_pp_group().is_last_rank:
            from .specialized_decode.cutedsl.gemm.k7_head import install_pk7_lm_head

            install_pk7_lm_head(self.lm_head)
        # --- end ----------------------------------------------------
        logit_scale = getattr(self.config, "logit_scale", 1.0)
        self.logits_processor = LogitsProcessor(
            self.config.vocab_size, scale=logit_scale
        )
        # decode_backend=latency_specialized: a specialized decode executor over
        # self.model, built by the model state once the weights are loaded.
        self.specialized_decode_config = specialized_decode_config(vllm_config)
        if self.specialized_decode_config is not None and self.model._k31_spill_plan:
            raise NotImplementedError(
                f"{K31_PP_MOE_SPILL_ENV} does not support the specialized decode"
            )
        self.specialized_decode: SpecializedDecode | None = None
        # The final norm is applied in compute_logits unless the specialized decode
        # applies it in forward.
        self.needs_norm_in_logits = True
        self.set_moe_parameters(vllm_config)

    def set_moe_parameters(self, vllm_config: VllmConfig) -> None:
        """Register the MegaMoE layers with EPLB (`MixtureOfExperts`).

        Only with `--enable-eplb`: without it the model reports no MoE layers, as
        before, so nothing else treats it as an EPLB model.
        """
        parallel_config = vllm_config.parallel_config
        self.num_expert_groups = 1
        self.moe_layers = []
        self.moe_mlp_layers = []
        example: KimiMoE | None = None
        if parallel_config.enable_eplb:
            for layer in self.model.layers:
                mlp = getattr(layer, "mlp", None)
                if isinstance(mlp, KimiMoE) and (
                    mlp.registers_with_eplb or getattr(mlp, "eplb_fi", False)
                ):
                    example = mlp
                    self.moe_mlp_layers.append(mlp)
                    self.moe_layers.append(mlp.experts)
        self.num_moe_layers = len(self.moe_layers)
        if parallel_config.enable_eplb and example is None:
            logger.warning_once(
                "--enable-eplb has no effect on Kimi K3 without MegaMoE layers "
                "(--moe-backend deep_gemm_mega_moe)."
            )
        if parallel_config.enable_elastic_ep and any(
            mlp.use_mega_moe for mlp in self.moe_mlp_layers
        ):
            raise NotImplementedError(
                "Kimi K3 MegaMoE does not support elastic EP: a MegaMoE layer sizes "
                "its expert slots and symmetric buffer once, at construction."
            )
        if example is None:
            self.num_logical_experts = 0
            self.num_physical_experts = 0
            self.num_local_physical_experts = 0
            self.num_routed_experts = 0
            self.num_shared_experts = 0
            self.num_redundant_experts = 0
            return
        self.num_logical_experts = example.n_logical_experts
        self.num_physical_experts = example.n_physical_experts
        self.num_local_physical_experts = example.n_local_physical_experts
        self.num_routed_experts = example.n_routed_experts
        self.num_shared_experts = example.n_shared_experts
        self.num_redundant_experts = example.n_redundant_experts

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        # Only elastic EP changes the physical expert count; set_moe_parameters
        # rejects it for MegaMoE layers (K31_EPLB_FI FusedMoE layers follow it).
        if any(moe.use_mega_moe for moe in self.moe_mlp_layers):
            raise NotImplementedError(
                "Kimi K3 MegaMoE layers cannot change their physical expert count."
            )
        assert self.num_local_physical_experts == num_local_physical_experts
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for moe in self.moe_mlp_layers:
            moe.n_local_physical_experts = num_local_physical_experts
            moe.n_physical_experts = num_physical_experts
            moe.n_redundant_experts = self.num_redundant_experts
            moe.experts.update_expert_map()

    def build_specialized_decode(self) -> None:
        from .specialized_decode.runtime.decode import SpecializedDecode

        if self.model._compressed_scale_device is not None:
            from . import compressed_scales

            compressed_scales.finalize(
                self.model.layers, self.model._compressed_scale_device
            )
        if getattr(self.specialized_decode, "stem_cache", None) is not None:
            raise RuntimeError("Immutable cached stem, restart the worker.")
        self.specialized_decode = SpecializedDecode(
            self.model, self.specialized_decode_config
        )
        # K31_LMHEAD_TP4=1: the DEP decode's lm_head vocab-parallel over each
        # node's DP ranks (collective over the world; no-op when off).
        from .specialized_decode.runtime import lmhead_tp4

        if lmhead_tp4.ON:
            lmhead_tp4.build(self.specialized_decode, self.lm_head)
        # From here on forward() returns normalized hidden states on every step: the
        # specialized decode's last AttnRes applies the norm, and forward() applies it
        # to each step that falls back to the stock forward (prefills, larger batches,
        # PIECEWISE steps).
        self.needs_norm_in_logits = False

    def get_model_state_cls(self) -> "type[ModelState]":
        from .model_state import KimiK3ModelState

        return KimiK3ModelState

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.specialized_decode is not None:
            return self.specialized_decode.embed_input_ids(input_ids)
        return self.model.embed_input_ids(input_ids)

    def make_empty_intermediate_tensors(
        self,
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> IntermediateTensors:
        return self.model.make_empty_intermediate_tensors(batch_size, dtype, device)

    def forward(  # type: ignore[override]
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        decode = self.specialized_decode
        if decode is not None:
            step = decode.plan(positions, intermediate_tensors)
            if step is not None:
                return decode.run(step, input_ids, inputs_embeds)
        hidden_states = self.model(
            input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs
        )
        if not self.needs_norm_in_logits:
            assert decode is not None
            hidden_states = decode.normalize(hidden_states)
        return hidden_states

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls,
        vllm_config: "VllmConfig",
    ) -> tuple[torch.dtype, ...]:
        return MambaStateDtypeCalculator.kda_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
            vllm_config.cache_config.mamba_ssm_cache_dtype,
        )

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: "VllmConfig"
    ) -> MambaStateShapes:
        parallel_config = vllm_config.parallel_config
        hf_config = vllm_config.model_config.hf_config
        tp_size = parallel_config.tensor_parallel_size
        num_spec = (
            vllm_config.speculative_config.num_speculative_tokens
            if vllm_config.speculative_config
            else 0
        )
        return MambaStateShapeCalculator.kda_state_shape(
            tp_size,
            hf_config.linear_attn_config["num_heads"],
            hf_config.linear_attn_config["head_dim"],
            conv_kernel_size=hf_config.linear_attn_config["short_conv_kernel_size"],
            num_spec=num_spec,
        )

    @classmethod
    def get_mamba_state_copy_func(
        cls,
    ) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.kda_state_copy_func()

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        # The model's final norm is applied here (not at the end of forward) so
        # that the pre-norm hidden states can be fed to the MTP draft model.
        if self.needs_norm_in_logits:
            hidden_states = self.model.norm(hidden_states, None)
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        if getattr(self.specialized_decode, "stem_cache", None) is not None:
            self.specialized_decode.stem_cache.invalidate()
        return loader.load_weights(weights)

    def process_weights_after_loading(self) -> None:
        """The specialized decode is built after the first load and keeps copies
        derived from the weights; refresh them after a reload."""
        # The specialized decode packs the DSA projections its own way.
        if self.specialized_decode_config is None:
            for module in self.model.modules():
                if isinstance(module, KimiK3DSAAttention):
                    module.pack_projections()
        if self.specialized_decode is not None:
            if self.model._compressed_scale_device is not None:
                from . import compressed_scales

                compressed_scales.verify(
                    self.model.layers, self.model._compressed_scale_device
                )
            self.specialized_decode.process_weights_after_loading()


_SMOKE_TRUNCATED_LAYERS = os.environ.get("VLLM_K31_SMOKE_TRUNCATED_LAYERS") == "1"
_LAYER_IDX_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def get_spec_layer_idx_from_weight_name(
    config: KimiLinearConfig, weight_name: str
) -> int | None:
    if hasattr(config, "num_nextn_predict_layers") and (
        config.num_nextn_predict_layers > 0
    ):
        layer_idx = config.num_hidden_layers
        for i in range(config.num_nextn_predict_layers):
            # Match regardless of the surrounding prefix. The name may arrive as
            # ``model.layers.{i}.``, a bare ``layers.{i}.`` (after AutoWeightsLoader
            # has stripped the ``model.`` prefix in the main model), or with the
            # multimodal ``language_model.model.layers.{i}.`` prefix.
            if f"layers.{layer_idx + i}." in weight_name:
                return layer_idx + i
    return None


@MULTIMODAL_REGISTRY.register_processor(
    KimiK3MultiModalProcessor,
    info=KimiK3ProcessingInfo,
    dummy_inputs=KimiK3DummyInputsBuilder,
)
class KimiK3ForConditionalGeneration(
    nn.Module,
    SupportsMultiModal,
    SupportsEncoderCudaGraph,
    SupportsPP,
    SupportsQuant,
    SupportsEagle3,
    HasInnerState,
    IsHybrid,
    SupportsReplaySSM,
    GQADraftKVCacheGrouping,
):
    """Kimi-K3 model with Kimi-K2.5 vision and KimiLinear text."""

    supports_encoder_tp_data = True
    supports_mm_device_do_normalize = True

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "language_model.layers.": "language_model.model.layers.",
            "mm_projector.proj.0": "mm_projector.linear_1",
            "mm_projector.proj.2": "mm_projector.linear_2",
        }
    )

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality in ("image", "image_embeds"):
            return "<|kimi_image_placeholder|>"
        raise ValueError(f"Unsupported modality: {modality}")

    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
    ) -> None:
        super().__init__()
        model_config = vllm_config.model_config
        config: KimiK3Config = model_config.hf_config
        self.config = config
        self.model_config = model_config
        quant_config = vllm_config.quant_config

        multimodal_config = model_config.multimodal_config
        assert multimodal_config is not None
        self.use_data_parallel = is_vit_use_data_parallel(
            config.vision_config.num_attention_heads
        )
        self.hidden_size = config.text_config.hidden_size
        self.device = current_platform.current_device()

        with self._mark_tower_model(vllm_config, "image"):
            self.vision_tower = MoonViT3dPretrainedModel(
                config.vision_config,
                quant_config=self._maybe_ignore_quant_config(quant_config),
                input_norm=build_mm_input_norm(vllm_config.model_config),
                prefix=maybe_prefix(prefix, "vision_tower"),
            )
            if is_meta_module(self.vision_tower):
                pass
            elif self._maybe_ignore_quant_config(quant_config) is not None:
                self.vision_tower = self.vision_tower.to(device=self.device)
            else:
                self.vision_tower = self.vision_tower.to(
                    device=self.device, dtype=model_config.dtype
                )

            vision_attn = self.vision_tower.encoder.blocks[0].attn
            if vision_attn.is_flash_attn_backend and vision_attn._fa_version == 4:
                from vllm.models.kimi_k3.nvidia.ops.vision_fa4_warmup import (
                    KimiK3VisionFA4WarmupConfig,
                    register_kimi_k3_vision_fa4_warmup,
                )

                merge_height, merge_width = config.vision_config.merge_kernel_size
                mm_config = model_config.get_multimodal_config()
                assert mm_config is not None
                register_kimi_k3_vision_fa4_warmup(
                    KimiK3VisionFA4WarmupConfig(
                        num_heads=vision_attn.num_heads,
                        head_dim=vision_attn.head_size,
                        dtype=vision_attn.dtype,
                        max_batch_size=(
                            vllm_config.scheduler_config.max_num_seqs
                            * mm_config.get_limit_per_prompt("image")
                        ),
                        max_seqlen=(
                            vllm_config.scheduler_config.max_num_encoder_input_tokens
                            * merge_height
                            * merge_width
                        ),
                    )
                )

            self.mm_projector = KimiK25MultiModalProjector(
                config=config.vision_config,
                out_hidden_size=config.text_config.hidden_size,
                use_data_parallel=self.use_data_parallel,
                quant_config=self._maybe_ignore_quant_config(quant_config),
                prefix=maybe_prefix(prefix, "mm_projector"),
            )
            if not is_meta_module(self.mm_projector):
                self.mm_projector = self.mm_projector.to(
                    device=self.device, dtype=model_config.dtype
                )

        self.quant_config = quant_config
        with self._mark_language_model(vllm_config):
            self.language_model = init_vllm_registered_model(
                vllm_config=vllm_config,
                hf_config=config.text_config,
                prefix=maybe_prefix(prefix, "language_model"),
                architectures=["KimiLinearForCausalLM"],
            )
        self.make_empty_intermediate_tensors = (  # type: ignore[method-assign]
            self.language_model.make_empty_intermediate_tensors
        )

    def process_weights_after_loading(self) -> None:
        self.language_model.process_weights_after_loading()

    # -- SupportsEncoderCudaGraph protocol methods --

    def get_encoder_cudagraph_config(self):
        from vllm.v1.worker.encoder_cudagraph_defs import EncoderCudaGraphConfig

        return EncoderCudaGraphConfig(
            modalities=["image"],
            buffer_keys=[
                "pixel_values",
                "pos_embeds",
                "rope_freqs_cis",
                "cu_seqlens",
                "max_seqlen",
                "sequence_lengths",
                "merge_gather_idx",
            ],
            out_hidden_size=self.hidden_size,
        )

    @staticmethod
    def _get_grid_thws(mm_kwargs: dict[str, Any]) -> list[list[int]]:
        grid_thws = mm_kwargs["grid_thws"]
        if not isinstance(grid_thws, list):
            grid_thws = grid_thws.tolist()
        return grid_thws

    @staticmethod
    def _get_pixel_values(mm_kwargs: dict[str, Any]) -> torch.Tensor:
        pixel_values = mm_kwargs["pixel_values"]
        if isinstance(pixel_values, list):
            pixel_values = torch.cat(pixel_values)
        if pixel_values.ndim in (3, 5):
            pixel_values = pixel_values.reshape(
                pixel_values.shape[0] * pixel_values.shape[1],
                *pixel_values.shape[2:],
            )
        return pixel_values

    def get_encoder_cudagraph_item_specs(self, mm_kwargs: dict[str, Any]):
        from vllm.v1.worker.encoder_cudagraph_defs import EncoderItemSpec

        kh, kw = self.config.vision_config.merge_kernel_size
        return [
            EncoderItemSpec(
                input_size=t * h * w,
                output_tokens=(h // kh) * (w // kw),
            )
            for t, h, w in self._get_grid_thws(mm_kwargs)
        ]

    def select_encoder_cudagraph_items(
        self, mm_kwargs: dict[str, Any], indices: list[int]
    ) -> dict[str, Any]:
        grid_thws = self._get_grid_thws(mm_kwargs)
        pixel_values = self._get_pixel_values(mm_kwargs)
        source_grid = mm_kwargs["grid_thws"]

        if not indices:
            empty_grid = (
                source_grid[:0] if isinstance(source_grid, torch.Tensor) else []
            )
            return {"pixel_values": pixel_values[:0], "grid_thws": empty_grid}

        patch_counts = [t * h * w for t, h, w in grid_thws]
        offsets = [0]
        for count in patch_counts:
            offsets.append(offsets[-1] + count)
        selected_pixel_values = torch.cat(
            [pixel_values[offsets[i] : offsets[i + 1]] for i in indices]
        )
        grid_device = (
            source_grid.device if isinstance(source_grid, torch.Tensor) else None
        )
        selected_grid = torch.tensor(
            [grid_thws[i] for i in indices],
            dtype=torch.long,
            device=grid_device,
        )
        return {"pixel_values": selected_pixel_values, "grid_thws": selected_grid}

    def prepare_encoder_cudagraph_capture_inputs(
        self,
        token_budget: int,
        max_batch_size: int,
        max_frames_per_batch: int,
        device: torch.device,
        dtype: torch.dtype,
        path: str = "default",
        axis_keys: tuple[Hashable, ...] | None = None,
    ):
        from vllm.v1.worker.encoder_cudagraph_defs import (
            EncoderCudaGraphCaptureInputs,
        )

        kh, kw = self.config.vision_config.merge_kernel_size
        per_item_output = (token_budget + max_batch_size - 1) // max_batch_size
        rope = self.vision_tower.encoder.rope_2d
        max_output_width = rope.max_width // kw
        max_output_height = rope.max_height // kh
        output_width = min(math.ceil(math.sqrt(per_item_output)), max_output_width)
        output_height = (per_item_output + output_width - 1) // output_width
        if output_height > max_output_height:
            output_height = max_output_height
            output_width = (per_item_output + output_height - 1) // output_height
        if output_width > max_output_width:
            raise ValueError(
                f"Encoder CUDA graph budget {token_budget} exceeds K3 RoPE "
                f"capacity for max_batch_size={max_batch_size}"
            )
        grid_thws = [
            [1, output_height * kh, output_width * kw] for _ in range(max_batch_size)
        ]

        patch_size: int | tuple[int, int] = self.config.vision_config.patch_size
        if isinstance(patch_size, int):
            patch_size = (patch_size, patch_size)
        total_patches = sum(t * h * w for t, h, w in grid_thws)
        pixel_values = torch.zeros(
            total_patches,
            3,
            patch_size[0],
            patch_size[1],
            device=device,
            dtype=self.vision_tower.patch_embed.input_norm.input_dtype or dtype,
        )
        metadata = self.vision_tower.prepare_encoder_cudagraph_metadata(
            grid_thws,
            max_batch_size=max_batch_size,
            max_seqlen_override=max(
                token_budget * kh * kw,
                max(t * h * w for t, h, w in grid_thws),
            ),
            device=device,
        )
        return EncoderCudaGraphCaptureInputs(
            values=metadata | {"pixel_values": pixel_values}
        )

    def prepare_encoder_cudagraph_replay_buffers(
        self,
        mm_kwargs: dict[str, Any],
        max_batch_size: int,
        max_frames_per_batch: int,
        path: str = "default",
    ):
        from vllm.v1.worker.encoder_cudagraph_defs import (
            EncoderCudaGraphReplayBuffers,
        )

        pixel_values = self._get_pixel_values(mm_kwargs)
        metadata = self.vision_tower.prepare_encoder_cudagraph_metadata(
            self._get_grid_thws(mm_kwargs),
            max_batch_size=max_batch_size,
            device=pixel_values.device,
        )
        return EncoderCudaGraphReplayBuffers(
            values=metadata | {"pixel_values": pixel_values}
        )

    def _project_encoder_features(self, image_features: torch.Tensor) -> torch.Tensor:
        projector_dtype = next(self.mm_projector.parameters()).dtype
        if image_features.dtype != projector_dtype:
            image_features = image_features.to(projector_dtype)
        output = self.mm_projector(image_features)
        return output.reshape(-1, output.shape[-1])

    def encoder_cudagraph_forward(
        self,
        values: dict[str, torch.Tensor],
        path: str = "default",
    ) -> torch.Tensor:
        pixel_values = values.pop("pixel_values")
        image_features = self.vision_tower(pixel_values, None, encoder_metadata=values)
        return self._project_encoder_features(image_features)

    def encoder_eager_forward(
        self,
        mm_kwargs: dict[str, Any],
        path: str = "default",
    ) -> torch.Tensor:
        image_features = self.vision_tower(
            self._get_pixel_values(mm_kwargs),
            self._get_grid_thws(mm_kwargs),
        )
        return self._project_encoder_features(torch.cat(image_features))

    def _maybe_ignore_quant_config(
        self, quant_config: QuantizationConfig | None
    ) -> QuantizationConfig | None:
        if isinstance(quant_config, compressed_tensors.CompressedTensorsConfig):
            return None
        return quant_config

    def _parse_and_validate_media_input(
        self, **kwargs: object
    ) -> KimiK25MediaPixelInputs | None:
        pixel_values = kwargs.pop("pixel_values", None)
        grid_thws = kwargs.pop("grid_thws", None)
        if pixel_values is None:
            return None

        if isinstance(pixel_values, list):
            pixel_values = torch.cat(cast(list[torch.Tensor], pixel_values), dim=0)
        if not isinstance(pixel_values, torch.Tensor):
            raise TypeError(
                "pixel_values must be a tensor or a list of tensors, "
                f"got {type(pixel_values)}"
            )

        if len(pixel_values.shape) == 5 or len(pixel_values.shape) == 3:
            pixel_values = pixel_values.reshape(
                pixel_values.shape[0] * pixel_values.shape[1], *pixel_values.shape[2:]
            )

        assert isinstance(grid_thws, torch.Tensor), (
            f"expect grid_thws to be a tensor, got {type(grid_thws)}"
        )
        grid_thws = grid_thws.reshape(-1, grid_thws.shape[-1])
        assert grid_thws.ndim == 2 and grid_thws.size(1) == 3, (
            f"unexpected shape for grid_thws: {grid_thws.shape}"
        )

        return KimiK25MediaPixelInputs(
            type="pixel_values",
            pixel_values=pixel_values,
            grid_thws=grid_thws,
        )

    def _process_media_input(
        self, media_input: KimiK25MediaPixelInputs
    ) -> list[torch.Tensor]:
        media_features = vision_tower_forward(
            self.vision_tower,
            media_input["pixel_values"],
            media_input["grid_thws"],
            mm_projector=self.mm_projector,
            use_data_parallel=self.use_data_parallel,
        )
        return media_features

    def embed_multimodal(self, **kwargs: object) -> NestedTensors | None:
        if (image_embeds := kwargs.get("image_embeds")) is not None:
            assert isinstance(image_embeds, torch.Tensor)
            num_tokens = cast(torch.Tensor, kwargs["image_num_tokens"])
            return image_embeds.split(num_tokens.flatten().tolist())
        media_input = self._parse_and_validate_media_input(**kwargs)
        if media_input is None:
            return None
        return self._process_media_input(media_input)

    def forward(  # type: ignore[override]
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        if intermediate_tensors is not None:
            inputs_embeds = None
        return self.language_model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )

    def compute_logits(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.language_model.compute_logits(hidden_states)

    def get_model_state_cls(self) -> "type[ModelState]":
        return self.language_model.get_model_state_cls()

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config: VllmConfig):
        text_config = vllm_config.model_config.hf_config.text_config
        temp_vllm_config = vllm_config.with_hf_config(text_config)
        return KimiLinearForCausalLM.get_mamba_state_dtype_from_config(temp_vllm_config)

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config: VllmConfig):
        text_config = vllm_config.model_config.hf_config.text_config
        temp_vllm_config = vllm_config.with_hf_config(text_config)
        return KimiLinearForCausalLM.get_mamba_state_shape_from_config(temp_vllm_config)

    @classmethod
    def get_mamba_state_copy_func(cls):
        return KimiLinearForCausalLM.get_mamba_state_copy_func()

    @classmethod
    def get_packed_hybrid_block_size(
        cls,
        vllm_config: VllmConfig,
        attn_page_size_1_token: int,
        mamba_page_size: int,
        alignment: int,
    ) -> int | None:
        return packed_dsa_block_size(
            vllm_config, attn_page_size_1_token, mamba_page_size, alignment
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        from . import nvfp4_view

        if nvfp4_view.enabled(self.config):
            # nvidia/Kimi-K3.1-Pro-NVFP4 through the MXFP4 model: NVFP4 experts -> MXFP4, MXFP8 -> BF16 (exact).
            weights = nvfp4_view.view_weights(weights)
        loader = AutoWeightsLoader(self)
        if getattr(self.language_model.specialized_decode, "stem_cache", None) is not None:
            self.language_model.specialized_decode.stem_cache.invalidate()
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
