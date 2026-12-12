# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-K3 multimodal model implementation for vLLM."""

import math
import sys
from collections.abc import Hashable, Iterable
from typing import TYPE_CHECKING, Any, cast

import torch
from torch import nn

import vllm.envs as envs
from vllm.config import ParallelConfig, VllmConfig, get_current_vllm_config_or_none
from vllm.config.kernel import gemm_comm_fusion_enabled
from vllm.distributed import (
    get_ep_group,
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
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
    MegaMoEWeightFormat,
)
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import (
    fused_grouped_topk,
)
from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    LinearBase,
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
    extract_layer_index,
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
from vllm.models.kimi_k3.nvidia.mxfp8 import selected as mxfp8_selected
from vllm.models.kimi_k3.nvidia.mxfp8 import takes_mxfp8_activation
from vllm.models.kimi_k3.nvidia.ops import (
    attn_res,
    mxfp8_act,
    prefill_glue,
)
from vllm.models.kimi_k3.nvidia.ops import sp_all_gather as sp_ag
from vllm.models.kimi_k3.nvidia.ops import sp_local_aux
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import NestedTensors
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.configs.kimi_k3 import KimiK3Config
from vllm.transformers_utils.configs.kimi_linear import KimiLinearConfig
from vllm.utils.math_utils import cdiv
from vllm.utils.multi_stream_utils import maybe_execute_in_parallel
from vllm.utils.torch_utils import aux_stream, is_meta_module
from vllm.v1.specialized_backend.selection import (
    SM107_SPECIALIZED,
    specialized_decode_backend,
    specialized_prefill_backend,
)
from vllm.v1.worker.gpu.spec_decode.verifier import SpecDecodeVerifier

from ..common.mm_preprocess import (
    KimiK3DummyInputsBuilder,
    KimiK3MultiModalProcessor,
    KimiK3ProcessingInfo,
)
from .specialized_decode.runtime import specialized_decode_config

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.flashinfer_moe_ep_sm107.subcalls import (
        PrefillSubcallExperts,
    )
    from vllm.v1.worker.gpu.model_states.interface import ModelState

    from .specialized_decode.runtime.decode import SpecializedDecode

logger = init_logger(__name__)

# Token-count cutoff for overlapping the MoE router gate with the routed-expert
# down projection on a separate CUDA stream (latent MoE). At or below this many
# tokens the launch-bound decode path benefits from multi-stream overlap; above
# it the GEMMs saturate the device and the cross-stream sync is pure overhead,
# so it falls back to sequential.
_ROUTED_DOWN_PROJ_STREAM_TOKEN_THRESHOLD = 256
# sm107_specialized prefill: MegaMoE chunks from this many tokens overlap again.
# The router GEMM (N = 896, a few waves) and its latency-bound top-k fill the
# latent down GEMM's last waves instead of running alone, and the shared experts
# run on their own stream beside that routing front (`KimiMoE._prefill_shared_stream`).
_ROUTED_DOWN_PROJ_STREAM_PREFILL_TOKENS = 4096

# KimiMoE._hybrid_ep before the layer's first forward has built it (or not).
_HYBRID_EP_UNBUILT = object()


def use_kimi_k3_sequence_parallel(vllm_config: VllmConfig) -> bool:
    """Select Kimi K3's model-level sequence parallel path.

    DeepGEMM MegaMoE requires distinct token shards on the TP/EP ranks, so it
    uses sequence parallelism with or without PP. Other MoE backends use it
    only for DP without PP.
    """
    parallel_config = vllm_config.parallel_config
    deep_gemm_mega_moe = vllm_config.kernel_config.moe_backend == "deep_gemm_mega_moe"
    # Without PP: any native MegaMoE (DeepGEMM or SM107) or DP, unless the routed
    # MoE runs on token shards instead (`use_moe_token_shard`, P workers).
    use_mega_moe = kimi_native_mega_moe(vllm_config)
    return (
        parallel_config.enable_expert_parallel
        and parallel_config.tensor_parallel_size > 1
        and not use_moe_token_shard(vllm_config)
        and (
            deep_gemm_mega_moe
            or (
                parallel_config.pipeline_parallel_size == 1
                and (use_mega_moe or parallel_config.data_parallel_size > 1)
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


def can_shard_sequence_parallel_shared_expert(vllm_config: VllmConfig) -> bool:
    """Whether the active MoE backend preserves the SP shared-expert contract.

    MegaMoE invokes the shared expert directly. DeepEP v2 invokes it through
    `MoERunner`, but its EP combine returns the routed output in the local
    sequence-sharded layout, so the shared expert can use the same
    all-gather/partial-GEMM/reduce-scatter implementation.
    """
    return (
        kimi_native_mega_moe(vllm_config)
        or vllm_config.parallel_config.all2all_backend == "deepep_v2"
    )


def uses_sm107_mega_moe(vllm_config: VllmConfig) -> bool:
    """Whether Kimi K3's routed experts run the SM107 MegaMoE extensions of
    `--moe-backend flashinfer_moe_ep_cutedsl` (alias `kimi_k3_mega_moe`): that
    backend on an SM107 (VR200) GPU. Elsewhere the backend keeps its stock path."""
    from vllm.config.kernel import FLASHINFER_MOE_EP_CUTEDSL

    if vllm_config.kernel_config.moe_backend != FLASHINFER_MOE_EP_CUTEDSL:
        return False
    from vllm.model_executor.layers.fused_moe.flashinfer_moe_ep_sm107.experts import (
        is_sm107_device,
    )

    return is_sm107_device()


def configure_sm107_mega_moe(vllm_config: VllmConfig) -> bool:
    """Set up the SM107 MegaMoE path of this process before the MoE layers are built
    (`uses_sm107_mega_moe`): register Kimi K3's die topology (the die-local expert
    streams and the DWDP die homing read it) and read the DWDP layout
    (`ParallelConfig.dwdp`). DWDP needs that path. Returns whether it runs."""
    parallel_config = vllm_config.parallel_config
    dwdp_mode = getattr(parallel_config, "dwdp", "off")
    if not uses_sm107_mega_moe(vllm_config):
        if dwdp_mode != "off":
            raise NotImplementedError(
                f"dwdp={dwdp_mode!r}: Kimi K3 implements DWDP on the SM107 MegaMoE "
                "only (--moe-backend flashinfer_moe_ep_cutedsl on an SM107 GPU)."
            )
        return False
    from vllm.model_executor.layers.fused_moe.flashinfer_moe_ep_sm107 import (
        die_local,
        dwdp,
    )

    if torch.cuda.is_available():
        from .specialized_decode.cutedsl.common import dies

        die_local.register_die_topology(dies)
    dwdp.configure(parallel_config)
    return True


def _dense_dwdp():
    """The SM107 MegaMoE non-expert DWDP module."""
    from vllm.model_executor.layers.fused_moe.flashinfer_moe_ep_sm107 import (
        dense_dwdp,
    )

    return dense_dwdp


def kimi_native_mega_moe(vllm_config: VllmConfig) -> bool:
    """Whether Kimi K3's MoE blocks run a native MegaMoE experts module (the router,
    latent projections and shared expert in the block): DeepGEMM MegaMoE, or the
    SM107 MegaMoE (`uses_sm107_mega_moe`)."""
    return vllm_config.kernel_config.moe_backend == (
        "deep_gemm_mega_moe"
    ) or uses_sm107_mega_moe(vllm_config)


def decode_weights_on_dies(vllm_config: VllmConfig) -> bool:
    """The SP specialized decode (`specialized_decode.runtime.sp_topology`) on a
    two-die part (VR200): its die-local GEMMs' BF16 weights are placed on the dies
    as each decoder layer is built."""
    if specialized_decode_backend(vllm_config) is None:
        return False
    from .specialized_decode.cutedsl.gemm.die_local import two_dies
    from .specialized_decode.runtime import sp_topology

    return sp_topology(vllm_config) and two_dies(torch.cuda.current_device())


# Smallest step (tokens, after CUDA-graph padding) whose token-shard MoE finishes with
# the fused GEMM-AR (`KimiMoE._token_shard_gemm_ar`). Smaller steps keep the
# separate all-reduce, which is faster there: on a TP8 prefill worker the fused path
# cost ~+2 ms per 128-token step and saved ~1 ms per 384-token step.
TOKEN_SHARD_GEMM_AR_MIN_TOKENS = 288

# P/D prefill workers at this decode-context-parallel size or wider run full sequence
# parallelism, not the MoE token shard (see `use_moe_token_shard`).
TOKEN_SHARD_MAX_DCP = 8


def use_moe_token_shard(vllm_config: VllmConfig) -> bool:
    """Whether the routed MoE runs on token shards over a replicated stream.

    On by policy on the prefill workers of a P/D deployment
    (`flashinfer_moe_ep_sm107.experts.pd_prefill_worker`, where it was measured;
    decode instances and unified serving keep their layout) with the SM107 MegaMoE
    (`uses_sm107_mega_moe`) at TP > 1, DP 1, PP 1. It replaces full sequence
    parallelism: attention, AttnRes and the shared experts stay as under plain TP
    (shared weights TP-sharded), and only the routed experts see one 1/TP token
    slice per rank (`KimiMoE._token_shard_forward`), whose shared down-projection's
    GEMM-AR adds them in its epilogue from TOKEN_SHARD_GEMM_AR_MIN_TOKENS tokens on.

    P workers with decode context parallelism of `TOKEN_SHARD_MAX_DCP` or more (the
    DCP8 low-latency prefill) keep full sequence parallelism instead: one GEMM-RS +
    SP all-gather per layer in place of two GEMM-ARs (half the link bytes) and
    AttnRes on the 1/TP shard. Measured on a TP8/DCP8 P worker (L130k, 4K-32K-token
    steps): -14..-15 % step vs the token shard.
    """
    parallel_config = vllm_config.parallel_config
    if (
        getattr(parallel_config, "decode_context_parallel_size", 1) or 1
    ) >= TOKEN_SHARD_MAX_DCP:
        return False
    if not (
        parallel_config.enable_expert_parallel
        and parallel_config.pipeline_parallel_size == 1
        and parallel_config.data_parallel_size == 1
        and parallel_config.tensor_parallel_size > 1
        and uses_sm107_mega_moe(vllm_config)
    ):
        return False
    from vllm.model_executor.layers.fused_moe.flashinfer_moe_ep_sm107.experts import (
        pd_prefill_worker,
    )

    return pd_prefill_worker(vllm_config)


def _selects_sm107_specialized_prefill(vllm_config: VllmConfig) -> bool:
    """Whether this deployment selects the Kimi K3 `sm107_specialized` prefill
    backend (`--additional-config '{"prefill_backend": "sm107_specialized"}'`)
    without a specialized decode on the same instance."""
    return (
        specialized_prefill_backend(vllm_config) == SM107_SPECIALIZED
        and specialized_decode_backend(vllm_config) is None
    )


def gemm_rs_ar_model_default(vllm_config: VllmConfig, all_reduce: bool) -> bool:
    """Kimi K3's choice for `kernel_config.gemm_comm_fusion="auto"`.

    GEMM-AR is the stock default on the plain-TP layout. GEMM-RS (sequence
    parallelism) is opt-in through `VLLM_ENABLE_GEMM_RS`, and the
    `sm107_specialized` prefill backend turns it on: on the 40-layer TP4 SP
    prefill step it replaced the separate GEMM + NCCL ring reduce-scatter at
    -4.4 % (17.4K tokens) and -3.5 % (8.2K tokens). A specialized decode
    instance keeps the unfused reduce-scatter its SP step reproduces.
    """
    if all_reduce:
        return True
    return envs.VLLM_ENABLE_GEMM_RS or _selects_sm107_specialized_prefill(vllm_config)


def maybe_init_gemm_rs_ar(vllm_config: VllmConfig, use_sequence_parallel: bool) -> bool:
    # The worker's static SP topology binds the singleton to exactly one mode:
    # GEMM-RS under sequence parallelism, GEMM-AR otherwise.
    all_reduce = not use_sequence_parallel
    mode = "GEMM-AR" if all_reduce else "GEMM-RS"
    if not gemm_comm_fusion_enabled(
        vllm_config.kernel_config.gemm_comm_fusion,
        all_reduce=all_reduce,
        model_default=gemm_rs_ar_model_default(vllm_config, all_reduce),
    ):
        return False

    # The kernel module pulls in cute_dsl, so import it only once the config
    # asks for it.
    from vllm.model_executor.kernels.linear.cute_dsl.gemm_rs_ar import (
        maybe_init_gemm_rs_ar as maybe_init_shared_gemm_rs_ar,
    )

    config = vllm_config.model_config.hf_text_config
    if not maybe_init_shared_gemm_rs_ar(
        vllm_config, N=config.hidden_size, all_reduce=all_reduce
    ):
        return False
    logger.info_once(
        "To disable %s, set --kernel-config '{\"gemm_comm_fusion\": \"off\"}'.",
        mode,
    )
    return True


def dsa_runs_gemm_rs_ar(vllm_config: VllmConfig, run_gemm_rs_ar: bool) -> bool:
    """Whether the DSA o_proj binds the fused GEMM-RS/AR: on the `sm107_specialized`
    prefill backend without a specialized decode on the same instance (as the KDA
    and MLA o_proj). A specialized-decode instance keeps the DSA o_proj unfused: its
    DSA layers reproduce the stock GEMM + all-reduce o_proj (TP16 non-SP decode),
    so the binding must not change that role's math or timing. Without either
    backend the stock DSA o_proj is unchanged."""
    return (
        run_gemm_rs_ar
        and prefill_glue.selected(vllm_config)
        and specialized_decode_backend(vllm_config) is None
    )


def gemm_ar_alias_out(vllm_config: VllmConfig | None) -> bool:
    """Whether the GEMM-AR o_proj hands its reduced output back as a view of the
    GEMM-AR workspace (`GemmRsAr.apply(copy_out=False)`, bitwise; no copy) on this
    instance: the `sm107_specialized` backend (prefill or decode side). The decoder
    layer consumes that output before the next GEMM-AR and copies it only where it
    keeps it longer (`_gemm_ar_owns`). Stock instances keep the copy."""
    return mxfp8_selected(vllm_config)


_GEMM_RS_AR_MODULE = "vllm.model_executor.kernels.linear.cute_dsl.gemm_rs_ar"


def _gemm_ar_owns(t: torch.Tensor) -> bool:
    """Whether `t` is a view of the GEMM-AR workspace: the GEMM-AR o_proj and the
    token-shard MoE hand their reduced output back as such a view (no copy;
    bitwise), and a layer that keeps it past the next GEMM-AR copies it. Never
    imports the kernel module: without it nothing owns `t`."""
    gemm_rs_ar = sys.modules.get(_GEMM_RS_AR_MODULE)
    if gemm_rs_ar is None:
        return False
    op = gemm_rs_ar._gemm_rs_ar
    return op is not None and op.all_reduce and op.owns(t)


def _aux_copy_keeps_prefix(
    prefix: torch.Tensor, delta: torch.Tensor | None, blocks: torch.Tensor
) -> bool:
    """For an AttnRes call that writes the DSpark aux capture (an explicit
    `prefix_out`): whether the capture is a copy and the die-local prefix stays
    the prefix. True under prefill dataflow C (no delta: the producers already
    added the previous outputs into the die-local prefix in place): the call
    writes the unchanged prefix to the capture as a side output and the next
    producers keep adding into the die-local prefix (they never touch the
    capture). Otherwise (a delta) the updated prefix moves to the capture and the
    call after it moves it back."""
    if delta is not None:
        return False
    from .specialized_prefill import attn_res_dielocal

    return attn_res_dielocal.is_prefix(prefix, blocks)


def _resid_step(prefix_sum: torch.Tensor | None, residual: torch.Tensor | None) -> bool:
    """The step part of prefill dataflow C (specialized_prefill.attn_res_resid):
    `prefix_sum` is the die-local prefix buffer of an attn_res_lp forward of at
    least `attn_res_resid.MIN_ROWS` rows (`use_for`: shorter steps keep the GEMM +
    AttnRes with a delta, which is faster there)."""
    if prefix_sum is None or residual is None:
        return False
    from .specialized_prefill import (
        attn_res_dielocal,
        attn_res_lp,
        attn_res_resid,
    )

    return (
        attn_res_resid.use_for(prefix_sum.shape[0])
        and attn_res_lp.active(residual, prefix_sum)
        and attn_res_dielocal.is_prefix(prefix_sum, residual)
    )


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
    ) -> None:
        super().__init__()

        self.shard_sequence_parallel = shard_sequence_parallel_mlp(
            hidden_size,
            intermediate_size,
            use_sequence_parallel,
            can_shard_sequence_parallel,
        )
        replicate = use_sequence_parallel and not self.shard_sequence_parallel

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
        vllm_config = get_current_vllm_config_or_none()
        # sm107_specialized (prefill or decode): the activation kernel writes
        # down_proj's MXFP8 input (online-MXFP8 down_proj, ops/mxfp8_act.py).
        self._mxfp8_producers = mxfp8_selected(vllm_config)
        if hidden_act == "silu":
            self.act_fn = SiluAndMul()
        elif hidden_act == "situ" and prefill_glue.selected(vllm_config):
            # sm107_specialized prefill: prefill-sized inputs on the vectorized
            # kernel (bitwise the CUDA op), the rest on the stock module.
            from vllm.models.kimi_k3.nvidia.ops.situ_and_mul import (
                KimiVecSituAndMul,
            )

            self.act_fn = KimiVecSituAndMul(
                beta=activation_situ_beta or 1.0,
                linear_beta=activation_situ_linear_beta,
            )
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

    # specialized_prefill.shared_situ.PrefillSharedSitu (sm107_specialized
    # prefill workers only, set after weight loading).
    _prefill_situ = None
    # gate_up_proj's weight rows are in the Rubin MegaMoE fused shared expert's
    # 16-row gate/up stripes: the SP specialized decode
    # (`specialized_decode.runtime.sp_mlp.stripe_shared_gate_up`) stripes the
    # weight in place so that its fused FC1 views this one copy. The stock
    # forwards (eager / PIECEWISE steps of that decode) de-stripe the GEMM output
    # in `_gate_up`. False everywhere else.
    gate_up_striped = False

    def _gate_up(self, x) -> torch.Tensor:
        """`[gate | up]` = gate_up_proj(x), de-striped when the weight is striped
        (`gate_up_striped`)."""
        gate_up, _ = self.gate_up_proj(x)
        if self.gate_up_striped:
            from vllm.model_executor.layers.fused_moe.flashinfer_moe_ep_sm107.weights import (  # noqa: E501
                deinterleave_gate_up_cols_16,
            )

            gate_up = deinterleave_gate_up_cols_16(gate_up)
        return gate_up

    def mxfp8_input(self) -> bool:
        """gate_up_proj takes an MXFP8 activation (QuantizedActivation)."""
        return (
            self._mxfp8_producers
            and not self.shard_sequence_parallel
            and takes_mxfp8_activation(self.gate_up_proj)
        )

    def _act_mxfp8_ok(self) -> bool:
        """The activation kernel can write down_proj's MXFP8 input."""
        fused = getattr(self, "_fused_act_quant", None)
        if fused is None:
            from vllm.models.kimi_k3.nvidia.ops.situ_and_mul import (
                KimiVecSituAndMul,
            )

            fused = (
                self._mxfp8_producers
                and self.gemm_rs_ar is None
                and not self.shard_sequence_parallel
                and isinstance(self.act_fn, (SiluAndMul, SituAndMul, KimiVecSituAndMul))
                and takes_mxfp8_activation(self.down_proj)
            )
            self._fused_act_quant = fused
        return fused

    def act_mxfp8_into(self, gate_up: torch.Tensor, out, col: int = 0) -> None:
        """Write `act_fn(gate_up)` as MXFP8 into columns `[col, col + d)` of
        `out` (an `mxfp8_act.Mxfp8Buffer`)."""
        if isinstance(self.act_fn, SiluAndMul):
            mxfp8_act.silu_and_mul_quantize(gate_up, out=out, col=col)
        else:
            act = cast(Any, self.act_fn)
            mxfp8_act.situ_and_mul_quantize_auto(
                gate_up, act.beta, act.linear_beta, out=out, col=col
            )

    def _act_mxfp8(self, gate_up: torch.Tensor):
        """The activation written as down_proj's MXFP8 input, or None."""
        if not self._act_mxfp8_ok():
            return None
        if isinstance(self.act_fn, SiluAndMul):
            return mxfp8_act.silu_and_mul_quantize(gate_up)
        act = cast(Any, self.act_fn)
        return mxfp8_act.situ_and_mul_quantize_auto(gate_up, act.beta, act.linear_beta)

    def resid_capable(self) -> bool:
        """`forward_resid` can run: the MXFP8 activation and an attn_res_resid
        GEMM for down_proj (sm107_specialized prefill AttnRes dataflow C)."""
        if self.shard_sequence_parallel or not self._act_mxfp8_ok():
            return False
        from .specialized_prefill import attn_res_resid

        return attn_res_resid.supported(self.down_proj)

    def forward_resid(self, x, prefix: torch.Tensor) -> torch.Tensor:
        """`prefix <- bf16(prefix + forward(x))` in place, the down_proj adding
        its BF16 output into `prefix` in its GEMM store
        (specialized_prefill.attn_res_resid). Returns `prefix`."""
        from .specialized_prefill import attn_res_resid

        situ = self._prefill_situ
        qa = situ.fused(x) if situ is not None else None
        if qa is None:
            gate_up = self._gate_up(x)
            if situ is not None:
                gate_up = situ.deinterleave(gate_up)
            qa = self._act_mxfp8(gate_up)
        gemm = attn_res_resid.gemm_for(self.down_proj)
        if qa is None or gemm is None:
            raise RuntimeError(
                "Kimi K3 shared expert: no MXFP8 down_proj input / attn_res_resid "
                "GEMM for the AttnRes prefix"
            )
        return gemm.add_into(qa, prefix)

    def forward(self, x):
        if self.shard_sequence_parallel:
            # Each rank holds a weight shard but only its own tokens, so it
            # cannot finish those tokens alone: gather the full token set,
            # compute this rank's partial for all of them, then reduce-scatter,
            # which sums across TP and restores the sequence sharding.
            x = sp_all_gather(x)
        situ = self._prefill_situ
        if situ is not None:
            # Prefill shared expert: the gate_up GEMM writes the MXFP8 SiTU
            # (specialized_prefill.shared_situ) at prefill-sized batches.
            qa = situ.fused(x)
            if qa is not None:
                return self.down_proj(qa)[0]
        gate_up = self._gate_up(x)
        if situ is not None:
            gate_up = situ.deinterleave(gate_up)
        # Online-MXFP8 down_proj: the activation kernel writes its MXFP8 input.
        qa = self._act_mxfp8(gate_up)
        if qa is not None:
            return self.down_proj(qa)[0]
        x = self.act_fn(gate_up)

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
        # sm107_specialized (prefill or decode): the latent norm writes the
        # online-MXFP8 up_proj's input (ops/mxfp8_act.py).
        self._mxfp8_producers = mxfp8_selected(get_current_vllm_config_or_none())
        self._fused_norm_quant: bool | None = None

    def _norm_mxfp8(self) -> bool:
        if self._fused_norm_quant is None:
            norm = self.norm
            self._fused_norm_quant = (
                self._mxfp8_producers
                and norm is not None
                and getattr(norm, "has_weight", True)
                and norm.variance_size_override is None
                and norm.weight.shape[0] % 256 == 0
                and norm.weight.shape[0] <= 8192
                and takes_mxfp8_activation(self.up_proj)
            )
        return self._fused_norm_quant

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
            if self._norm_mxfp8():
                # Online-MXFP8 up_proj: the latent norm writes its MXFP8 input.
                qa = mxfp8_act.rms_norm_quantize(
                    hidden_states, self.norm.weight, self.norm.variance_epsilon
                )
                out, _ = self.up_proj(qa)
                return out if residual is None else residual.add_(out)
            hidden_states = self.norm(hidden_states)
        if residual is not None and isinstance(
            self.up_proj.quant_method, UnquantizedLinearMethod
        ):
            return residual.addmm_(hidden_states, self.up_proj.weight.t())
        hidden_states, _ = self.up_proj(hidden_states)
        if residual is not None:
            return residual.add_(hidden_states)
        return hidden_states


def kimi_k3_mega_moe_weight_format(
    quant_config: QuantizationConfig | None, prefix: str
) -> MegaMoEWeightFormat:
    """Routed-expert checkpoint format of the SM107 MegaMoE block at `prefix`.

    ModelOpt checkpoints name it per layer (the MIXED_PRECISION quantized_layers
    entry of `{prefix}.experts`, or a whole-model NVFP4 export): NVFP4 runs the
    native NVFP4 kernel. Every other checkpoint is the canonical MXFP4 one. Raises
    for ModelOpt expert formats the kernel cannot load.
    """
    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptMixedPrecisionConfig,
        ModelOptNvFp4Config,
    )

    if isinstance(quant_config, ModelOptMixedPrecisionConfig):
        algo = quant_config._resolve_quant_algo(f"{prefix}.experts")
    elif isinstance(quant_config, ModelOptNvFp4Config):
        algo = quant_config.quant_method.upper()
    else:
        return MEGA_MOE_MXFP4
    if algo == "NVFP4":
        return MEGA_MOE_NVFP4
    raise NotImplementedError(
        f"{prefix}.experts: the SM107 MegaMoE has no path for ModelOpt {algo} experts."
    )


# Checkpoint suffix -> parameter suffix of the MegaMoE experts, per format.
_MEGA_MOE_EXPERT_SUFFIXES = {
    MEGA_MOE_MXFP4.name: (
        ("weight_packed", "weight"),
        ("weight_scale", "weight_scale"),
    ),
    MEGA_MOE_NVFP4.name: (
        ("weight_scale_2", "weight_scale_2"),
        ("weight_scale", "weight_scale"),
        ("input_scale", "input_scale"),
        ("weight", "weight"),
    ),
}


def _sm107_physical_experts(
    vllm_config: VllmConfig, num_experts: int, ep_size: int
) -> int:
    """Physical routed experts per layer on the SM107 MegaMoE: the logical count
    plus redundant slots: `eplb_config.num_redundant_experts` under EPLB, else just
    enough to make the count divisible by the EP size (e.g. 896 + 4 at EP12).
    Config-only, so every rank agrees. Other backends keep the logical count."""
    if not uses_sm107_mega_moe(vllm_config):
        return num_experts
    parallel_config = vllm_config.parallel_config
    if parallel_config.enable_eplb:
        return num_experts + parallel_config.eplb_config.num_redundant_experts
    return num_experts + (-num_experts) % ep_size


def make_kimi_k3_mega_moe_expert_params_mapping(
    num_experts: int,
    weight_format: MegaMoEWeightFormat = MEGA_MOE_MXFP4,
) -> list[tuple[str, str, int, str]]:
    suffixes = _MEGA_MOE_EXPERT_SUFFIXES.get(weight_format.name)
    if suffixes is None:
        raise NotImplementedError(
            f"No Kimi K3 MegaMoE expert mapping for {weight_format.name!r} weights."
        )
    mapping = []
    for expert_id in range(num_experts):
        for shard_id in ("w1", "w2", "w3"):
            param_prefix = "w13" if shard_id in ("w1", "w3") else "w2"
            for suffix, param_suffix in suffixes:
                mapping.append(
                    (
                        f"experts.{param_prefix}_{param_suffix}",
                        f"experts.{expert_id}.{shard_id}.{suffix}",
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
        self.use_mega_moe = kimi_native_mega_moe(vllm_config)
        self.use_sm107_mega_moe = uses_sm107_mega_moe(vllm_config)
        # SM107 MegaMoE prefill workers: the routed MoE on 1/TP token shards over a
        # replicated stream (exclusive with sequence parallelism).
        self.moe_token_shard = self.use_sm107_mega_moe and use_moe_token_shard(
            vllm_config
        )
        assert not (self.moe_token_shard and use_sequence_parallel)
        # sm107_specialized prefill: prefill-sized batches run the bitwise
        # row-parallel twins of the routing glue (ops/prefill_glue.py).
        self.specialized_prefill = prefill_glue.selected(vllm_config)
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
                # parallelism (PP > 1) the TP-sharded partials must be reduced; the
                # token shard reduces the partial with the routed rows itself.
                reduce_results=(
                    self.use_mega_moe
                    and not use_sequence_parallel
                    and not self.moe_token_shard
                ),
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

        # MoE token shard: the shared down-projection's GEMM-AR kernel adds this
        # rank's routed rows in its epilogue, so the one reduction per MoE layer
        # runs on the fused multimem path instead of a separate all-reduce.
        self._token_shard_gemm_ar = None
        if self.moe_token_shard and run_gemm_rs_ar and self.shared_experts is not None:
            from vllm.model_executor.kernels.linear.cute_dsl.gemm_rs_ar import (
                get_gemm_rs_ar,
            )

            gemm_rs_ar = get_gemm_rs_ar()
            if gemm_rs_ar.all_reduce and gemm_rs_ar.can_run(
                self.shared_experts.down_proj
            ):
                gemm_rs_ar.enable_residual()
                self._token_shard_gemm_ar = gemm_rs_ar
            else:
                gemm_rs_ar.warn_incompatible_projection()
        # The layer output may stay a view of the GEMM-AR workspace (no copy) when
        # its only consumer is the next AttnRes, which reads it before that layer's
        # o_proj GEMM-AR reuses the workspace (Kimi K3's AttnRes stack).
        self._token_shard_alias_out = config.attn_res_block_size is not None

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
                (
                    prefill_glue.KimiRowsRMSNorm
                    if self.specialized_prefill
                    else RMSNorm
                )(self.moe_hidden_size, eps=config.rms_norm_eps)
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
            # sm107_specialized prefill: the shared experts beside the routing
            # front of MegaMoE prefill chunks (`_prefill_shared_stream`).
            if self.specialized_prefill and self.use_mega_moe:
                self._prefill_shared_side_stream = torch.cuda.Stream()
                self._prefill_shared_events = (
                    torch.cuda.Event(),
                    torch.cuda.Event(),
                )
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

        # SM107 MegaMoE only: EP-uniform sub-calls of prefill-sized batches, and
        # the shared expert on a side stream beside the (SM-capped) launch.
        self._prefill_subcalls: "PrefillSubcallExperts | None" = None
        self._shared_overlap = False
        # Set by pack_projections(): (pack along N, pack along K, latent, inter).
        self._packed_moe: tuple | None = None
        if self.use_mega_moe:
            ep_group = get_ep_group()
            ep_size = ep_group.world_size
            ep_rank = ep_group.rank_in_group
            self.n_routed_experts = num_experts
            self.n_logical_experts = num_experts
            self.n_shared_experts = self.num_shared_experts or 0
            if self.use_sm107_mega_moe:
                # SM107 MegaMoE: redundant slots under EPLB, else padded to a
                # multiple of the EP size (_sm107_physical_experts).
                num_physical_experts = _sm107_physical_experts(
                    vllm_config, num_experts, ep_size
                )
                if num_physical_experts % ep_size != 0:
                    raise ValueError(
                        f"Kimi K3 num_experts={num_experts} must be divisible by "
                        f"EP size {ep_size}."
                    )
                num_local_experts = num_physical_experts // ep_size
                self.n_redundant_experts = num_physical_experts - num_experts
                self.n_physical_experts = num_physical_experts
            else:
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
                num_physical_experts = self.n_physical_experts
            self.n_local_physical_experts = num_local_experts
            max_num_tokens = vllm_config.scheduler_config.max_num_batched_tokens
            if use_sequence_parallel or self.moe_token_shard:
                # The layer only sees this rank's shard of the batch (divided once:
                # sp_shard pads to a multiple of the TP size).
                max_num_tokens = cdiv(max_num_tokens, self.tp_size)
            activation = MegaMoEActivation(
                "situ",
                alpha=activation_situ_beta or 1.0,
                beta=activation_situ_linear_beta or 0.0,
            )
            if self.use_sm107_mega_moe:
                self.experts = self._make_sm107_experts(
                    vllm_config,
                    quant_config,
                    max_num_tokens=max_num_tokens,
                    num_physical_experts=num_physical_experts,
                    num_experts=num_experts,
                    num_local_experts=num_local_experts,
                    experts_start_idx=ep_rank * num_local_experts,
                    top_k=num_experts_per_token,
                    activation=activation,
                    use_sequence_parallel=use_sequence_parallel,
                    prefix=prefix,
                )
            else:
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
                    activation=activation,
                    weight_format=MEGA_MOE_MXFP4,
                    prefix=f"{prefix}.experts",
                )
        else:
            self.experts = FusedMoEFactory(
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

    def _make_sm107_experts(
        self,
        vllm_config: VllmConfig,
        quant_config: QuantizationConfig | None,
        *,
        max_num_tokens: int,
        num_physical_experts: int,
        num_experts: int,
        num_local_experts: int,
        experts_start_idx: int,
        top_k: int,
        activation: MegaMoEActivation,
        use_sequence_parallel: bool,
        prefix: str,
    ) -> nn.Module:
        """The routed experts on the SM107 MegaMoE (`uses_sm107_mega_moe`), with the
        prefill sub-call policy (TP1 wide EP) and, under sequence parallelism, the
        replicated shared expert overlapped on a side stream."""
        from vllm.model_executor.layers.fused_moe.flashinfer_moe_ep_sm107.experts import (  # noqa: E501
            Sm107MegaMoEExperts,
        )
        from vllm.model_executor.layers.fused_moe.flashinfer_moe_ep_sm107.subcalls import (  # noqa: E501
            PrefillSubcallExperts,
            prefill_moe_policy,
        )

        policy = prefill_moe_policy(
            tp_size=self.tp_size,
            sequence_parallel=use_sequence_parallel,
            token_shard=self.moe_token_shard,
            max_num_tokens=max_num_tokens,
        )
        experts = Sm107MegaMoEExperts(
            vllm_config,
            max_num_tokens=max_num_tokens if policy is None else policy.capacity,
            num_experts=num_physical_experts,
            num_logical_experts=num_experts,
            num_local_experts=num_local_experts,
            experts_start_idx=experts_start_idx,
            top_k=top_k,
            hidden_size=self.moe_hidden_size,
            intermediate_size=self.padded_moe_intermediate_size,
            activation=activation,
            weight_format=kimi_k3_mega_moe_weight_format(quant_config, prefix),
            routed_scaling_factor=self.routed_scaling_factor,
            prefix=f"{prefix}.experts",
        )
        if policy is not None and policy.subcalls:
            self._prefill_subcalls = PrefillSubcallExperts(
                experts,
                policy.capacity,
                vllm_config.parallel_config.data_parallel_size,
            )
        # Sequence parallelism: the replicated shared expert (no collective) runs on
        # a side stream concurrently with the MegaMoE launch, whose persistent grid
        # is capped to leave it SMs; joined before the up-projection adds it. Same
        # kernels and math, only concurrent.
        self._shared_overlap = (
            use_sequence_parallel
            and isinstance(self.shared_experts, KimiMLP)
            and not self.shared_experts.shard_sequence_parallel
        )
        if self._shared_overlap:
            experts.reserve_sms_for_shared_expert()
            self._shared_stream = aux_stream()
            self._shared_events = (torch.cuda.Event(), torch.cuda.Event())
        return experts

    def _routed_experts(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        """MegaMoE routed experts; SM107 prefill-sized batches run as EP-uniform
        capacity sub-calls (`flashinfer_moe_ep_sm107.subcalls`)."""
        subcalls = self._prefill_subcalls
        if subcalls is None:
            return self.experts(hidden_states, topk_weights, topk_ids)
        return subcalls(hidden_states, topk_weights, topk_ids)

    def _router(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """The gate logits; for MegaMoE the grouped top-k `(weights, ids)`."""
        router_logits, _ = self.gate(hidden_states)
        if not self.use_mega_moe:
            return router_logits, None
        bias = self.gate.e_score_correction_bias.data
        if self.specialized_prefill and prefill_glue.use_router_topk(
            router_logits,
            bias,
            self.experts.top_k,
            self.num_expert_group,
            self.topk_group,
            self.moe_router_activation_func,
        ):
            # Bitwise `fused_grouped_topk` (sigmoid, one group), one warp
            # per token instead of one block.
            return prefill_glue.router_topk(
                router_logits,
                bias,
                self.experts.top_k,
                self.moe_renormalize,
                self.routed_scaling_factor,
            )
        return fused_grouped_topk(
            hidden_states=hidden_states,
            gating_output=router_logits,
            topk=self.experts.top_k,
            renormalize=self.moe_renormalize,
            e_score_correction_bias=bias,
            num_expert_group=self.num_expert_group,
            topk_group=self.topk_group,
            scoring_func=self.moe_router_activation_func,
            routed_scaling_factor=self.routed_scaling_factor,
        )

    def _down_proj_stream_for(self, num_tokens: int) -> torch.cuda.Stream | None:
        """The aux stream that overlaps the router with the routed down projection:
        decode-sized batches, and on the sm107_specialized prefill MegaMoE chunks
        of at least `_ROUTED_DOWN_PROJ_STREAM_PREFILL_TOKENS` tokens."""
        if num_tokens <= _ROUTED_DOWN_PROJ_STREAM_TOKEN_THRESHOLD:
            return self._down_proj_stream
        if (
            self.specialized_prefill
            and self.use_mega_moe
            and num_tokens >= _ROUTED_DOWN_PROJ_STREAM_PREFILL_TOKENS
        ):
            return self._down_proj_stream
        return None

    def _shared_mxfp8_input(self) -> bool:
        """The latent down_proj and the shared experts' gate_up_proj both read the
        layer input as online MXFP8 (sm107_specialized producers): quantize it
        once for both."""
        fused = getattr(self, "_fused_input_quant", None)
        if fused is None:
            shared = self.shared_experts
            fused = (
                not self.moe_token_shard
                and self.use_mega_moe
                and self.routed_expert_down_proj is not None
                and isinstance(shared, KimiMLP)
                and shared.mxfp8_input()
                and takes_mxfp8_activation(self.routed_expert_down_proj)
            )
            self._fused_input_quant = fused
        return fused

    def pack_projections(self) -> None:
        """TP1 latent MegaMoE with online-MXFP8 shared experts (wide-EP DEP,
        sm107_specialized producers): pack the four dense MoE GEMMs into two.

        * along N: `[routed latent down ; shared gate_up]` on the layer input
          (one MXFP8 quantization, one weight stream);
        * along K: `[shared down | routed latent up]` on
          `[act(shared gate_up) | norm(MegaMoE output)]`, which is the layer
          output `shared + routed` in one GEMM (FP32 accumulation; replaces the
          up projection's BF16 beta-add of the shared output)."""
        # Rebuilt on every call: after a reload the packed scales are stale.
        self._packed_moe = None
        shared = self.shared_experts
        transform = self.routed_output_transform
        if (
            self.moe_token_shard
            or not self.use_mega_moe
            or self.tp_size != 1
            or transform is None
            or self.routed_expert_down_proj is None
            or not isinstance(shared, KimiMLP)
            or not shared.mxfp8_input()
            or not shared._act_mxfp8_ok()
            or not transform._norm_mxfp8()
            or not takes_mxfp8_activation(
                self.routed_expert_down_proj, shared.down_proj
            )
        ):
            return
        from .mxfp8 import PackedMxfp8Linear, can_pack_mxfp8

        down, gate_up = self.routed_expert_down_proj, shared.gate_up_proj
        if not (
            can_pack_mxfp8([down, gate_up])
            and can_pack_mxfp8([shared.down_proj, transform.up_proj], along_k=True)
        ):
            return
        latent = down.output_size_per_partition
        inter = shared.down_proj.input_size_per_partition
        self._packed_moe = (
            PackedMxfp8Linear([down, gate_up]),
            PackedMxfp8Linear([shared.down_proj, transform.up_proj], along_k=True),
            latent,
            inter,
        )

    def _packed_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """The MoE layer on the packed GEMMs of `pack_projections`."""
        assert self._packed_moe is not None
        assert self.routed_output_transform is not None
        assert self.routed_output_transform.norm is not None
        shared = cast(KimiMLP, self.shared_experts)
        pack_n, pack_k, latent, inter = self._packed_moe
        num_tokens = hidden_states.shape[0]
        x = mxfp8_act.quantize(hidden_states)
        (router_output, topk_ids), y = maybe_execute_in_parallel(
            lambda: self._router(hidden_states),
            lambda: pack_n(x),
            self._down_proj_events[0],
            self._down_proj_events[1],
            self._down_proj_stream
            if num_tokens <= _ROUTED_DOWN_PROJ_STREAM_TOKEN_THRESHOLD
            else None,
        )
        assert topk_ids is not None
        # [act(shared gate_up) | norm(routed latent out)]: the packed down/up
        # GEMM input; the shared half is written before MegaMoE runs.
        act = mxfp8_act.Mxfp8Buffer(
            num_tokens, inter + latent, hidden_states.device, hidden_states.dtype
        )
        shared.act_mxfp8_into(y[:, latent:], act, 0)
        routed = self._routed_experts(y[:, :latent], router_output, topk_ids)
        norm = self.routed_output_transform.norm
        mxfp8_act.rms_norm_quantize(
            routed, norm.weight, norm.variance_epsilon, out=act, col=inter
        )
        return pack_k(act.activation())

    def _prefill_shared_stream(self, num_tokens: int) -> torch.cuda.Stream | None:
        """sm107_specialized prefill: the stream that overlaps the shared experts
        with the routing front of a MegaMoE prefill chunk (from
        `_ROUTED_DOWN_PROJ_STREAM_PREFILL_TOKENS` tokens), else None. Shared
        experts that issue a collective (TP-sharded with a reduction, GEMM-AR,
        sequence-parallel sharding) stay on the main stream."""
        stream = getattr(self, "_prefill_shared_side_stream", None)
        shared = self.shared_experts
        if (
            stream is None
            or self._shared_overlap
            or not isinstance(shared, KimiMLP)
            or self.routed_expert_down_proj is None
            or num_tokens < _ROUTED_DOWN_PROJ_STREAM_PREFILL_TOKENS
            or shared.shard_sequence_parallel
            or shared.gemm_rs_ar is not None
            or (shared.down_proj.tp_size > 1 and shared.down_proj.reduce_results)
        ):
            return None
        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture

        if BreakableCUDAGraphCapture.is_active():
            return None
        return stream

    def _maybe_overlap_router_and_down_proj(
        self,
        hidden_states: torch.Tensor,
        down_proj_input: "torch.Tensor | QuantizedActivation | None" = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Compute the routed-expert down projection alongside the router,
        overlapping them on separate CUDA streams when latent MoE is enabled.

        The router gate and the down projection both read `hidden_states`, so
        the gate runs on the default stream and the down projection on the aux
        stream, joined via `maybe_execute_in_parallel`. For MegaMoE the
        grouped top-k selection consumes only the gate logits, so it also runs
        on the default stream and overlaps the down projection.
        `down_proj_input`: the down projection's input when it differs from
        `hidden_states` (the layer input's shared MXFP8 quantization).

        Returns:
            `(routed_hidden_states, router_output, topk_ids)`.
            `routed_hidden_states` is the down-projected latent (or the
            original `hidden_states` when latent MoE is disabled). For MegaMoE
            `router_output` holds the grouped top-k weights and `topk_ids`
            the selected experts; otherwise `router_output` holds the raw gate
            logits and `topk_ids` is `None`.

        """
        down_proj = self.routed_expert_down_proj
        if down_proj is None:
            router_output, topk_ids = self._router(hidden_states)
            return hidden_states, router_output, topk_ids
        num_tokens = hidden_states.shape[0]
        proj_input = hidden_states if down_proj_input is None else down_proj_input
        (router_output, topk_ids), (routed_hidden_states, _) = (
            maybe_execute_in_parallel(
                lambda: self._router(hidden_states),
                lambda: down_proj(proj_input),
                self._down_proj_events[0],
                self._down_proj_events[1],
                self._down_proj_stream_for(num_tokens),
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
            and dep_moe_supported(self)
            and not se.shard_sequence_parallel
            and se.gemm_rs_ar is None
            and self.routed_expert_down_proj is not None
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

    def _token_shard_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """MegaMoE on this rank's 1/TP token slice; `hidden_states` replicated.

        The routed path (router, latent down-projection, MegaMoE dispatch / FC1 /
        FC2 / combine, latent norm + up-projection) runs on rows
        `[rank * chunk, rank * chunk + chunk)` only, while the TP-sharded shared
        experts produce their partial for every row. The routed output is
        accumulated into this rank's rows of that partial, so a single all-reduce
        sums the shared partials and places every rank's routed rows: one
        collective per MoE layer instead of the plain TP path's latent and hidden
        all-reduces, and no replicated routed-side work.
        """
        assert self.routed_output_transform is not None
        assert self.shared_experts is not None
        num_tokens = hidden_states.shape[0]
        local = sp_shard(hidden_states)
        chunk = local.shape[0]
        is_padding = None
        if envs.VLLM_MOE_SKIP_PADDING:
            ctx_padding = (
                get_forward_context().is_padding
                if is_forward_context_available()
                else None
            )
            if ctx_padding is not None:
                ctx_padding = ctx_padding[:num_tokens]
            is_padding = sp_padding_mask(ctx_padding, hidden_states)
        routed_hidden_states, router_output, topk_ids = (
            self._maybe_overlap_router_and_down_proj(local)
        )
        assert topk_ids is not None
        routed = self.experts(
            routed_hidden_states, router_output, topk_ids, is_padding=is_padding
        )
        start = get_tensor_model_parallel_rank() * chunk
        rows = max(0, min(chunk, num_tokens - start))
        gemm_ar = self._token_shard_gemm_ar
        if (
            gemm_ar is not None
            and num_tokens >= TOKEN_SHARD_GEMM_AR_MIN_TOKENS
            and gemm_ar.should_run(hidden_states)
        ):
            # Shared gate/up + activation, then the shared down-projection's
            # GEMM-AR adds this rank's routed rows (latent norm + up-projection)
            # in its epilogue and all-reduces in the same kernel.
            shared = self.shared_experts
            gate_up = shared._gate_up(hidden_states)
            act = shared.act_fn(gate_up)
            routed_rows = (
                self.routed_output_transform(routed[:rows]) if rows > 0 else None
            )
            return gemm_ar.apply(
                act,
                shared.down_proj,
                residual=routed_rows,
                residual_row0=start,
                copy_out=not self._token_shard_alias_out,
            )
        # TP-sharded shared experts (reduce_results=False): this rank's partial.
        output = self.shared_experts(hidden_states)
        if rows > 0:
            # Latent norm + up-projection accumulated into this rank's rows in the
            # GEMM's beta-add epilogue.
            self.routed_output_transform(
                routed[:rows], residual=output[start : start + rows]
            )
        return tensor_model_parallel_all_reduce(output)

    def takes_shared_mxfp8_input(self) -> bool:
        """forward() can take the shared experts' gate_up input as MXFP8 from the
        producer of the layer input (`shared_mxfp8_input`, the sm107_specialized
        prefill post-attention AttnRes): the MegaMoE path with online-MXFP8
        shared experts that quantizes nothing else from the layer input (BF16
        router and latent down_proj)."""
        return (
            not self.moe_token_shard
            and self.use_mega_moe
            and self._packed_moe is None
            and isinstance(self.shared_experts, KimiMLP)
            and self.shared_experts.mxfp8_input()
            and not self._shared_mxfp8_input()
        )

    def resid_capable(self) -> bool:
        """`forward(resid_prefix=...)` can run (sm107_specialized prefill AttnRes
        dataflow C): MegaMoE with the shared expert's down_proj on an
        attn_res_resid GEMM and the BF16 latent up-projection's beta-add
        epilogue."""
        cap = getattr(self, "_resid_capable", None)
        if cap is None:
            t = self.routed_output_transform
            cap = self._resid_capable = bool(
                self.specialized_prefill
                and not self.moe_token_shard
                and self.use_mega_moe
                and self._packed_moe is None
                and isinstance(self.shared_experts, KimiMLP)
                and self.shared_experts.resid_capable()
                and t is not None
                and not t._norm_mxfp8()
                and isinstance(t.up_proj.quant_method, UnquantizedLinearMethod)
            )
        return cap

    def forward(
        self,
        hidden_states: torch.Tensor,
        shared_mxfp8_input: QuantizedActivation | None = None,
        resid_prefix: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`shared_mxfp8_input`: the shared experts' gate_up input as MXFP8
        (`takes_shared_mxfp8_input`). `resid_prefix` (prefill AttnRes dataflow
        C, `resid_capable`): the AttnRes prefix the layer output is added into.
        The shared expert's down_proj adds its output into it in its GEMM store
        and the latent up-projection beta-adds the routed output (the stock
        P + (S + R) reassociated as (P + S) + R: the same roundings); returns the
        prefix."""
        num_tokens, hidden_size = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_size)
        if self.moe_token_shard:
            return self._token_shard_forward(hidden_states).view(
                num_tokens, hidden_size
            )
        # Upstream's hybrid DEP MoE schedule (VLLM_KIMI_K3_HYBRID_EP_MOE, off by
        # default; None unless eligible), for calls without the prefill dataflow
        # inputs (it returns the layer output, not an AttnRes prefix).
        ep = self._hybrid_ep_layer() if self.use_mega_moe else None
        if (
            ep is not None
            and shared_mxfp8_input is None
            and resid_prefix is None
            and ep.serves(num_tokens)
        ):
            return ep.run(hidden_states)
        if self._packed_moe is not None:
            return self._packed_forward(hidden_states).view(num_tokens, hidden_size)
        # Online MXFP8: one quantization of the layer input for the latent
        # down_proj and the shared gate_up_proj (each would quantize its own).
        mxfp8_input = (
            mxfp8_act.quantize(hidden_states) if self._shared_mxfp8_input() else None
        )
        if shared_mxfp8_input is not None:
            assert mxfp8_input is None and self.use_mega_moe
        # The shared expert reads the un-projected hidden states, so it stays
        # outside the latent-space MegaMoE launch.
        shared_input: torch.Tensor | QuantizedActivation = (
            shared_mxfp8_input
            if shared_mxfp8_input is not None
            else hidden_states
            if mxfp8_input is None
            else mxfp8_input
        )
        shared_experts = self.shared_experts
        prefill_shared = self._prefill_shared_stream(num_tokens)
        shared_output: torch.Tensor | None = None
        if prefill_shared is not None:
            # The shared experts run beside the router, its top-k and the latent
            # down GEMM and join before MegaMoE (whose persistent grid takes
            # every SM): same kernels and math, only concurrent.
            assert isinstance(shared_experts, KimiMLP)
            start, done = self._prefill_shared_events
            start.record()
            with torch.cuda.stream(prefill_shared):
                start.wait()
                if resid_prefix is not None:
                    shared_output = shared_experts.forward_resid(
                        shared_input, resid_prefix
                    )
                else:
                    shared_output = shared_experts(shared_input)
                done.record()
        # Overlap the gate with the routed down projection; the returned hidden
        # states are already down-projected.
        routed_hidden_states, router_output, topk_ids = (
            self._maybe_overlap_router_and_down_proj(hidden_states, mxfp8_input)
        )
        if prefill_shared is not None:
            done.wait()
            assert self.routed_output_transform is not None
            assert topk_ids is not None
            final_hidden_states = self._routed_experts(
                routed_hidden_states, router_output, topk_ids
            )
            final_hidden_states = self.routed_output_transform(
                final_hidden_states, residual=shared_output
            )
        elif self.use_mega_moe and resid_prefix is not None:
            assert self.routed_output_transform is not None
            assert topk_ids is not None
            assert isinstance(shared_experts, KimiMLP)
            final_hidden_states = self._routed_experts(
                routed_hidden_states, router_output, topk_ids
            )
            shared_output = shared_experts.forward_resid(shared_input, resid_prefix)
            final_hidden_states = self.routed_output_transform(
                final_hidden_states, residual=shared_output
            )
        elif self.use_mega_moe:
            assert self.routed_output_transform is not None
            assert topk_ids is not None
            if self._shared_overlap:
                assert shared_experts is not None
                final_hidden_states, shared_output = maybe_execute_in_parallel(
                    lambda: self._routed_experts(
                        routed_hidden_states, router_output, topk_ids
                    ),
                    lambda: shared_experts(shared_input),
                    self._shared_events[0],
                    self._shared_events[1],
                    self._shared_stream,
                )
            else:
                final_hidden_states = self._routed_experts(
                    routed_hidden_states, router_output, topk_ids
                )
                shared_output = (
                    shared_experts(shared_input)
                    if shared_experts is not None
                    else None
                )
            # The shared output is folded into the up-projection GEMM's beta-add
            # epilogue, so combining the two branches costs no extra kernel.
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
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.layer_idx = int(prefix.rsplit(".", 1)[1])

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
        # sm107_specialized prefill: the prefill AttnRes kernels
        # (specialized_prefill.attn_res_*), chosen per call by shape.
        self.specialized_prefill = prefill_glue.selected(vllm_config)
        if config.is_kda_layer(layer_idx):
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
                    run_gemm_rs_ar=dsa_runs_gemm_rs_ar(vllm_config, run_gemm_rs_ar),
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

        if self.use_sequence_parallel:
            self.self_attn.o_proj.reduce_results = False
        # sm107_specialized: the GEMM-AR o_proj hands back a view of the GEMM-AR
        # workspace (no copy); this layer copies it only where it keeps it past
        # the next GEMM-AR (`_gemm_ar_owns`, AttnRes block-write layers).
        if gemm_ar_alias_out(vllm_config) and hasattr(
            self.self_attn, "gemm_ar_copy_out"
        ):
            self.self_attn.gemm_ar_copy_out = False

        if self.is_moe_layer:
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
            )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

        attn_res_block_size = config.attn_res_block_size
        self.use_attn_res = attn_res_block_size is not None
        if self.use_attn_res:
            assert attn_res_block_size is not None
            self.attn_res_block_size = attn_res_block_size
            self.is_block_write_layer = layer_idx % self.attn_res_block_size == 0
            self.block_write_idx = layer_idx // self.attn_res_block_size
            self.prev_valid_blocks = cdiv(layer_idx, self.attn_res_block_size)
            # sm107_specialized prefill: set by the model for one forward when
            # the previous layer is a DSpark aux layer; the pre-attention
            # AttnRes writes its updated prefix (= the aux state, one BF16 add)
            # there (`KimiLinearModel._aux_from_next_attn_res`).
            self._aux_prefix_out: torch.Tensor | None = None
            self._aux_prefix_used = False
            self.self_attention_res_norm = RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
            self.mlp_res_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.self_attention_res_proj = ReplicatedLinear(
                config.hidden_size,
                1,
                bias=False,
                quant_config=None,
                prefix=f"{prefix}.self_attention_res_proj",
            )
            self.mlp_res_proj = ReplicatedLinear(
                config.hidden_size,
                1,
                bias=False,
                quant_config=None,
                prefix=f"{prefix}.mlp_res_proj",
            )
        if decode_weights_on_dies(vllm_config):
            from .specialized_decode.cutedsl.gemm.die_local import place_layer_on_dies

            place_layer_on_dies(self)

    def _run_self_attn(
        self,
        positions: torch.Tensor,
        hidden_states: "torch.Tensor | QuantizedActivation",
        resid_prefix: tuple[torch.Tensor, bool] | None = None,
    ) -> torch.Tensor:
        if resid_prefix is not None:
            return self.self_attn(
                hidden_states=hidden_states,
                positions=positions,
                resid_prefix=resid_prefix,
            )
        return self.self_attn(
            hidden_states=hidden_states,
            positions=positions,
        )

    def _attn_res(
        self,
        prefix: torch.Tensor,
        delta: torch.Tensor | None,
        blocks: torch.Tensor,
        *args,
        call: int,
        prefix_out: torch.Tensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """AttnRes with a BF16 output -> (output, updated prefix). On a prefill
        forward planned by `attn_res_lp.begin` (sm107_specialized prefill) the
        precomputed-logit kernel runs AttnRes call `call`; the prefix moves to
        `prefix_out` when given (the DSpark aux capture), else to the die-local
        prefix buffer on VR200. Under dataflow C (no delta, the prefix is the
        die-local buffer) the aux capture is a copy and the prefix stays
        (`_aux_copy_keeps_prefix`). The native kernel otherwise."""
        if self.specialized_prefill:
            from .specialized_prefill import attn_res_dielocal, attn_res_lp

            if attn_res_lp.active(blocks, prefix):
                keep = prefix_out is not None and _aux_copy_keeps_prefix(
                    prefix, delta, blocks
                )
                if prefix_out is None:
                    prefix_out = attn_res_dielocal.prefix_out(prefix, blocks)
                out, _ = attn_res_lp.attn_res(
                    prefix,
                    delta,
                    blocks,
                    call,
                    kwargs["num_blocks"],
                    kwargs["block_write_idx"],
                    args[2],
                    kwargs["output_norm_eps"],
                    bf16_out=True,
                    quant_out=False,
                    prefix_out=prefix_out,
                )
                assert out is not None
                return out, prefix if prefix_out is None or keep else prefix_out
        if prefix_out is not None:
            raise RuntimeError(
                "Kimi K3 AttnRes: an explicit prefix_out needs the planned "
                "prefill (attn_res_lp) kernel"
            )
        return attn_res(prefix, delta, blocks, *args, **kwargs), prefix

    def _take_aux_prefix_out(self) -> torch.Tensor | None:
        """The aux capture buffer this forward's pre-attention AttnRes writes
        its updated prefix to (consumed once), or None."""
        dst = getattr(self, "_aux_prefix_out", None)
        if dst is not None:
            self._aux_prefix_out = None
            self._aux_prefix_used = True
        return dst

    def _attn_res_mxfp8_capabilities(self) -> tuple[bool, bool]:
        """(pre, post): the pre-attention / post-attention AttnRes output feeds
        an online-MXFP8 projection that can take it as MXFP8 from the AttnRes
        epilogue (specialized_prefill.attn_res_mxfp8 / attn_res_lp): the KDA
        in_proj (the pre-attention AttnRes' only consumer) and the MegaMoE
        shared experts' gate_up (`KimiMoE.takes_shared_mxfp8_input`; the router
        and latent down_proj read the BF16 output)."""
        caps = getattr(self, "_attn_res_mxfp8_caps", None)
        if caps is None:
            base = (
                self.specialized_prefill
                and self.use_attn_res
                and not self.use_sequence_parallel
            )
            pre = bool(
                base
                and isinstance(self.self_attn, KimiK3DeltaAttention)
                and takes_mxfp8_activation(self.self_attn.in_proj_qkvgfab)
            )
            post = bool(
                base
                and isinstance(self.mlp, KimiMoE)
                and self.mlp.takes_shared_mxfp8_input()
            )
            caps = self._attn_res_mxfp8_caps = (pre, post)
        return caps

    def _attn_res_mxfp8_capability(self) -> bool:
        """Any AttnRes of this layer takes the MXFP8 epilogue (the prefill AttnRes
        MXFP8 kernels are built at load when one does)."""
        return any(KimiDecoderLayer._attn_res_mxfp8_capabilities(self))

    def _attn_res_mxfp8_consumers(
        self, prefix_sum: torch.Tensor | None
    ) -> tuple[bool, bool]:
        """The capabilities, for this step's shape (prefill chunks only)."""
        caps = self._attn_res_mxfp8_capabilities()
        if not (caps[0] or caps[1]) or prefix_sum is None:
            return False, False
        from .specialized_prefill import attn_res_mxfp8

        if not attn_res_mxfp8.use_for(prefix_sum):
            return False, False
        return caps

    def _pre_attn_mxfp8(self, prefix_sum: torch.Tensor | None) -> bool:
        """The pre-attention capability, for this step's shape."""
        return self._attn_res_mxfp8_consumers(prefix_sum)[0]

    def _pre_attn_res_mxfp8(
        self,
        prefix_sum: torch.Tensor,
        hidden_states: torch.Tensor | None,
        residual: torch.Tensor,
    ) -> tuple["QuantizedActivation", torch.Tensor]:
        """`_pre_attn_norm` AttnRes with the MXFP8 output (the KDA in_proj
        input) -> (activation, updated prefix)."""
        from .specialized_prefill import (
            attn_res_dielocal,
            attn_res_lp,
            attn_res_mxfp8,
        )

        widx = self.block_write_idx if self.is_block_write_layer else -1
        if attn_res_lp.active(residual, prefix_sum):
            prefix_out = self._take_aux_prefix_out()
            keep = prefix_out is not None and _aux_copy_keeps_prefix(
                prefix_sum, hidden_states, residual
            )
            if prefix_out is None:
                prefix_out = attn_res_dielocal.prefix_out(prefix_sum, residual)
            _, qa = attn_res_lp.attn_res(
                prefix_sum,
                hidden_states,
                residual,
                2 * self.layer_idx,
                self.prev_valid_blocks,
                widx,
                self.input_layernorm.weight,
                self.input_layernorm.variance_epsilon,
                bf16_out=False,
                quant_out=True,
                prefix_out=prefix_out,
            )
            assert qa is not None
            return qa, prefix_sum if prefix_out is None or keep else prefix_out
        _, qa = attn_res_mxfp8.attn_res_mxfp8(
            prefix_sum,
            hidden_states,
            residual,
            self.self_attention_res_norm.weight,
            self.self_attention_res_proj.weight.squeeze(0),
            self.input_layernorm.weight,
            num_blocks=self.prev_valid_blocks,
            block_write_idx=widx,
            eps=self.self_attention_res_norm.variance_epsilon,
            output_norm_eps=self.input_layernorm.variance_epsilon,
            bf16_out=False,
        )
        return qa, prefix_sum

    def _post_attn_res_mxfp8(
        self,
        prefix_sum: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        attn_resid: bool,
    ) -> tuple[torch.Tensor, "QuantizedActivation", torch.Tensor]:
        """`_post_attn_norm` AttnRes with the BF16 output (the router and the
        latent down_proj) and the MXFP8 one (the shared experts' gate_up) ->
        (output, activation, updated prefix). `attn_resid`: the attention
        output is already in the prefix (dataflow C)."""
        from .specialized_prefill import (
            attn_res_dielocal,
            attn_res_lp,
            attn_res_mxfp8,
        )

        if self.is_block_write_layer and not attn_resid:
            # The prefix sum lives across later layers' GEMM-ARs: never keep a
            # view of the GEMM-AR workspace (`_gemm_ar_owns`).
            if _gemm_ar_owns(hidden_states):
                hidden_states = hidden_states.clone()
            prefix_sum = hidden_states
        delta = None if self.is_block_write_layer or attn_resid else hidden_states
        num_blocks = self.prev_valid_blocks + self.is_block_write_layer
        if attn_res_lp.active(residual, prefix_sum):
            prefix_out = attn_res_dielocal.prefix_out(prefix_sum, residual)
            out, qa = attn_res_lp.attn_res(
                prefix_sum,
                delta,
                residual,
                2 * self.layer_idx + 1,
                num_blocks,
                -1,
                self.post_attention_layernorm.weight,
                self.post_attention_layernorm.variance_epsilon,
                bf16_out=True,
                quant_out=True,
                prefix_out=prefix_out,
            )
            assert out is not None and qa is not None
            return out, qa, prefix_sum if prefix_out is None else prefix_out
        out, qa = attn_res_mxfp8.attn_res_mxfp8(
            prefix_sum,
            delta,
            residual,
            self.mlp_res_norm.weight,
            self.mlp_res_proj.weight.squeeze(0),
            self.post_attention_layernorm.weight,
            num_blocks=num_blocks,
            block_write_idx=-1,
            eps=self.mlp_res_norm.variance_epsilon,
            output_norm_eps=self.post_attention_layernorm.variance_epsilon,
            bf16_out=True,
        )
        assert out is not None
        return out, qa, prefix_sum

    def _resid_attention(
        self, prefix_sum: torch.Tensor | None, residual: torch.Tensor | None
    ) -> bool:
        """Whether the attention output producer (the KDA o_proj) adds into the
        die-local AttnRes prefix in its GEMM store (prefill dataflow C,
        specialized_prefill.attn_res_resid): only while `prefix_sum` is the
        die-local prefix buffer of an attn_res_lp forward of at least
        `attn_res_resid.MIN_ROWS` rows (`_resid_step`: shorter steps keep the
        GEMM + AttnRes with a delta, which is faster there)."""
        if not self.specialized_prefill or prefix_sum is None or residual is None:
            return False
        cap = getattr(self, "_resid_attn_cap", None)
        if cap is None:
            cap = self._resid_attn_cap = (
                self.use_attn_res
                and not self.use_sequence_parallel
                and isinstance(self.self_attn, KimiK3DeltaAttention)
                and self.self_attn.resid_capable()
            )
        return bool(cap) and _resid_step(prefix_sum, residual)

    def _resid_mlp(
        self, prefix_sum: torch.Tensor | None, residual: torch.Tensor | None
    ) -> bool:
        """Whether the MoE output producers (the shared expert's down_proj, then
        the latent up-projection's beta-add) add into the die-local AttnRes
        prefix (prefill dataflow C, `KimiMoE.resid_capable`), on the same step
        policy as the attention side (`_resid_step`). Only with the
        post-attention MXFP8 AttnRes (`forward`)."""
        if not self.specialized_prefill or prefix_sum is None or residual is None:
            return False
        cap = getattr(self, "_resid_mlp_cap", None)
        if cap is None:
            cap = self._resid_mlp_cap = (
                self.use_attn_res
                and not self.use_sequence_parallel
                and isinstance(self.mlp, KimiMoE)
                and self.mlp.resid_capable()
            )
        return bool(cap) and _resid_step(prefix_sum, residual)

    def _pre_attn_norm(
        self,
        hidden_states: torch.Tensor | None,
        residual: torch.Tensor | None,
        prefix_sum: torch.Tensor | None,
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
        hidden_states, prefix_sum = self._attn_res(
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
            call=2 * self.layer_idx,
            prefix_out=self._take_aux_prefix_out(),
        )
        return hidden_states, prefix_sum, residual

    def _post_attn_norm(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        prefix_sum: torch.Tensor | None,
        attn_resid: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """`attn_resid`: the attention output is already in the prefix (prefill
        dataflow C: `hidden_states` is the prefix buffer itself), so the AttnRes
        reads the prefix alone."""
        if not self.use_attn_res:
            hidden_states, residual = self.post_attention_layernorm(
                hidden_states, residual
            )
            return hidden_states, prefix_sum, residual

        assert prefix_sum is not None
        if attn_resid:
            prefix_delta = None
        elif self.is_block_write_layer:
            # The prefix sum lives across later layers' GEMM-ARs: never keep a
            # view of the GEMM-AR workspace (`_gemm_ar_owns`).
            if _gemm_ar_owns(hidden_states):
                hidden_states = hidden_states.clone()
            prefix_sum = hidden_states
            prefix_delta = None
        else:
            prefix_delta = hidden_states
        mlp_valid_blocks = self.prev_valid_blocks + self.is_block_write_layer
        hidden_states, prefix_sum = self._attn_res(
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
            call=2 * self.layer_idx + 1,
        )
        return hidden_states, prefix_sum, residual

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor | None,
        residual: torch.Tensor | None,
        prefix_sum: torch.Tensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
        """Returns `(hidden_states, prefix_sum, residual)`. `hidden_states` is
        None when the MoE output producers already added the layer output into
        the AttnRes prefix (sm107_specialized prefill dataflow C)."""
        attn_input: torch.Tensor | QuantizedActivation
        pre_mxfp8, post_mxfp8 = self._attn_res_mxfp8_consumers(prefix_sum)
        if pre_mxfp8:
            # sm107_specialized prefill: the AttnRes writes the KDA in_proj's
            # MXFP8 input (its only consumer) instead of BF16.
            assert prefix_sum is not None and residual is not None
            attn_input, prefix_sum = self._pre_attn_res_mxfp8(
                prefix_sum, hidden_states, residual
            )
        else:
            hidden_states, prefix_sum, residual = self._pre_attn_norm(
                hidden_states, residual, prefix_sum
            )
            assert hidden_states is not None
            attn_input = hidden_states

        M = None
        if self.use_sequence_parallel:
            assert isinstance(attn_input, torch.Tensor)
            attn_input = sp_ag.kimi_sp_all_gather(attn_input)
            # Remove SP padding before attention.
            attn_input = attn_input[: positions.shape[0]]
            M = attn_input.shape[0]

        # Prefill dataflow C (sm107_specialized): the KDA o_proj and the MoE
        # shared down_proj / latent up-projection add their outputs into the
        # die-local AttnRes prefix (attn_res_resid), and the AttnRes calls after
        # them read the prefix alone.
        resid_attn = self._resid_attention(prefix_sum, residual)
        resid_mlp = post_mxfp8 and self._resid_mlp(prefix_sum, residual)

        # Attention.
        hidden_states = self._run_self_attn(
            positions,
            attn_input,
            (prefix_sum, not self.is_block_write_layer) if resid_attn else None,
        )

        # GEMM-RS returns the local sequence shard; standard O-proj preserves M.
        if self.use_sequence_parallel and hidden_states.shape[0] == M:
            # Add SP padding if needed, and then perform reduce scatter.
            hidden_states = sp_reduce_scatter(hidden_states)

        assert residual is not None
        if post_mxfp8:
            # sm107_specialized prefill: the AttnRes also writes the shared
            # experts' MXFP8 gate_up input (the router / latent down_proj read
            # the BF16 output).
            assert prefix_sum is not None
            hidden_states, shared_mxfp8, prefix_sum = self._post_attn_res_mxfp8(
                prefix_sum, hidden_states, residual, attn_resid=resid_attn
            )
            if resid_mlp:
                assert prefix_sum is not None
                self.mlp(
                    hidden_states,
                    shared_mxfp8_input=shared_mxfp8,
                    resid_prefix=prefix_sum,
                )
                return None, prefix_sum, residual
            hidden_states = self.mlp(hidden_states, shared_mxfp8_input=shared_mxfp8)
            return hidden_states, prefix_sum, residual

        hidden_states, prefix_sum, residual = self._post_attn_norm(
            hidden_states, residual, prefix_sum, attn_resid=resid_attn
        )

        # MoE/MLP.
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
    # Set by a drafter that takes sequence-shard aux states (ops/sp_local_aux.py).
    drafter_takes_local_aux = False

    packed_modules_mapping = {
        "gate_up_proj": ["gate_proj", "up_proj"],
        "in_proj_qkvgfab": ["q_proj", "k_proj", "v_proj", "b_proj", "f_a_proj"],
        "conv1d": ["q_conv1d", "k_conv1d", "v_conv1d"],
        "fused_qkv_a_proj": ["q_a_proj", "kv_a_proj_with_mqa"],
        "fused_qkv_a_g_proj": ["q_a_proj", "kv_a_proj_with_mqa", "g_proj"],
    }

    supports_aux_hidden_states_over_pp = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()

        config = vllm_config.model_config.hf_text_config
        self.config = config
        self.attn_res_block_size: int | None = config.attn_res_block_size
        self.use_attn_res = self.attn_res_block_size is not None
        parallel_config = vllm_config.parallel_config
        # Die topology and DWDP layout before the MegaMoE experts are built.
        self.use_sm107_mega_moe = configure_sm107_mega_moe(vllm_config)
        self.use_sequence_parallel = use_kimi_k3_sequence_parallel(vllm_config)
        if self.use_sequence_parallel:
            logger.info_once(
                "Kimi K3 model-level sequence parallelism is enabled.",
                scope="global",
            )
        # sm107_specialized prefill: the prefill AttnRes kernels.
        self.specialized_prefill = prefill_glue.selected(vllm_config)

        self.vocab_size = config.vocab_size

        # GEMM-RS/AR uses NCCL symmetric-memory multicast, which requires all
        # TP ranks to belong to one NVLink domain.
        self.run_gemm_rs_ar = maybe_init_gemm_rs_ar(
            vllm_config, self.use_sequence_parallel
        )
        # sm107_specialized prefill: the decoder layers' SP all-gather pushes
        # into a symmetric-memory buffer of the largest step above the custom
        # all-gather's size (ops/sp_all_gather.py); stock otherwise.
        if self.use_sequence_parallel and prefill_glue.selected(vllm_config):
            sp_ag.init_sp_all_gather(
                vllm_config, config.hidden_size, vllm_config.model_config.dtype
            )

        if get_pp_group().is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                prefix=f"{prefix}.embed_tokens",
            )
            if self.use_sm107_mega_moe:
                _dense_dwdp().shard_table(self.embed_tokens.weight)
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

        def get_layer(prefix: str):
            layer = KimiDecoderLayer(
                config,
                vllm_config,
                prefix,
                aux_stream=aux_stream,
                run_gemm_rs_ar=self.run_gemm_rs_ar,
                topk_indices_buffer=self.topk_indices_buffer,
                register_with_eplb=vllm_config.parallel_config.enable_eplb,
            )
            if self.use_sm107_mega_moe:
                # Non-expert DWDP shards each layer's weights once it exists.
                _dense_dwdp().shard_layer(layer, extract_layer_index(prefix))
            return layer

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            get_layer,
            prefix=f"{prefix}.layers",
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

    def _aux_from_next_attn_res(
        self,
        layer_idx: int,
        prefix_sum: torch.Tensor | None,
        block_residual: torch.Tensor | None,
    ) -> bool:
        """Whether the aux state after `layer_idx` (prefix_sum + the pending
        MLP output) is captured as the updated prefix the next AttnRes call of
        this rank writes anyway: sm107_specialized prefill forwards on the
        attn_res_lp plan with the die-local buffers (no call updates a foreign
        prefix in place, and the call after it moves the prefix back to the
        die-local buffer, so the capture is never written again). Saves one
        [tokens, hidden] BF16 add per aux layer; the values are the same."""
        if not (
            self.specialized_prefill
            and self.use_attn_res
            and not self._aux_attn_res_stream
            and prefix_sum is not None
            and block_residual is not None
            and (layer_idx + 1 < self.end_layer or get_pp_group().is_last_rank)
        ):
            return False
        from .specialized_prefill import attn_res_dielocal, attn_res_lp

        return (
            attn_res_lp.active(block_residual, prefix_sum)
            and attn_res_dielocal.kernel_args(block_residual)[0] is not None
        )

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
            # Dataflow C (no pending output): the prefix buffer itself is
            # updated in place by the next layers' producers.
            return prefix.clone() if pending_mlp_out is None else prefix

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

    def _prefill_attn_res_rows(self, hidden_states: torch.Tensor) -> bool:
        """sm107_specialized prefill and a prefill-sized forward: the prefill
        AttnRes kernels (specialized_prefill.attn_res_*) take its calls."""
        if not self.specialized_prefill:
            return False
        from .specialized_prefill import attn_res_mxfp8

        return attn_res_mxfp8.use_for(hidden_states)

    def _attn_res_lp_plan(self) -> Any:
        """Per-call AttnRes queries of the whole forward (layer l: 2 l
        pre-attention, 2 l + 1 post-attention; the final AttnRes last) for the
        precomputed-logit prefill kernel (attn_res_lp), built once from the
        loaded weights."""
        plan = getattr(self, "_attn_res_lp_plan_cache", None)
        if plan is None:
            from .specialized_prefill import attn_res_lp

            norms = []
            for layer in self.layers[self.start_layer : self.end_layer]:
                layer = cast(KimiDecoderLayer, layer)
                norms.append(
                    (layer.self_attention_res_norm, layer.self_attention_res_proj)
                )
                norms.append((layer.mlp_res_norm, layer.mlp_res_proj))
            norms.append((self.output_attn_res_norm, self.output_attn_res_proj))
            assert self.attn_res_block_size is not None
            plan = self._attn_res_lp_plan_cache = attn_res_lp.Plan(
                [(nm.weight, pj.weight.squeeze(0)) for nm, pj in norms],
                [nm.variance_epsilon for nm, _ in norms],
                self.attn_res_block_size,
                self.num_attn_res_blocks,
            )
        return plan

    def _final_attn_res(
        self,
        prefix_sum: torch.Tensor,
        hidden_states: torch.Tensor | None,
        residual: torch.Tensor,
        prefix_out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The final AttnRes (no output norm). On a planned prefill forward
        (attn_res_lp) it is the plan's last call, which releases the plan
        state; `prefix_out` (the last layer's DSpark aux capture) receives its
        updated prefix."""
        if self.specialized_prefill:
            from .specialized_prefill import attn_res_lp

            if attn_res_lp.active(residual, prefix_sum):
                out, _ = attn_res_lp.attn_res(
                    prefix_sum,
                    hidden_states,
                    residual,
                    2 * self.end_layer,
                    self.num_attn_res_blocks,
                    -1,
                    None,
                    0.0,
                    bf16_out=True,
                    quant_out=False,
                    prefix_out=prefix_out,
                )
                assert out is not None
                return out
        if prefix_out is not None:
            raise RuntimeError(
                "Kimi K3 AttnRes: an explicit prefix_out needs the planned "
                "prefill (attn_res_lp) kernel"
            )
        return attn_res(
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
            # One decoder-layer SP all-gather per layer: their buffer slots
            # (ops/sp_all_gather.py).
            sp_ag.begin_forward(self.end_layer - self.start_layer)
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
            block_residual = None
            if residual is None and self._prefill_attn_res_rows(hidden_states):
                # sm107_specialized prefill on VR200: block rows homed per die
                # for die-local AttnRes reads (None on a single-die device).
                from .specialized_prefill import attn_res_dielocal

                block_residual = attn_res_dielocal.block_residual(
                    hidden_states, self.num_attn_res_blocks
                )
            if block_residual is None:
                block_residual = hidden_states.new_empty(
                    hidden_states.size(0),
                    self.num_attn_res_blocks,
                    hidden_states.size(1),
                )
            if residual is not None:
                block_residual[:, : residual.size(1), :].copy_(residual)
            elif (
                self._prefill_attn_res_rows(hidden_states)
                and self.start_layer == 0
                and get_pp_group().is_last_rank
            ):
                # sm107_specialized prefill: block logits precomputed per block
                # write (attn_res_lp), for every AttnRes call of this forward.
                from .specialized_prefill import attn_res_lp

                attn_res_lp.begin(self._attn_res_lp_plan(), block_residual)
            prefix_sum = hidden_states
            hidden_states = None
            residual = block_residual

        dense = _dense_dwdp().get() if self.use_sm107_mega_moe else None
        # sm107_specialized prefill (attn_res_lp plan): the aux state after layer
        # i is the prefix the next AttnRes call (layer i + 1's pre-attention
        # one, or the final one) writes anyway (prefix + MLP output, one BF16
        # add); that call writes it to a fresh buffer instead of the die-local
        # prefix buffer (`_aux_from_next_attn_res`).
        aux_dst: torch.Tensor | None = None
        for layer_idx, layer in enumerate(
            self.layers[self.start_layer : self.end_layer],
            start=self.start_layer,
        ):
            if dense is not None:
                dense.layer_start(layer_idx)
            if aux_dst is not None:
                layer._aux_prefix_out = aux_dst
                layer._aux_prefix_used = False
            hidden_states, prefix_sum, residual = layer(
                positions=positions,
                hidden_states=hidden_states,
                prefix_sum=prefix_sum,
                residual=residual,
            )
            if aux_dst is not None:
                layer._aux_prefix_out = None
                if not layer._aux_prefix_used:
                    raise RuntimeError(
                        f"Kimi K3 aux capture: layer {layer_idx} did not write the "
                        "aux state (its pre-attention AttnRes left the LP kernel)"
                    )
                aux_hidden_states.append(aux_dst)
                aux_dst = None
            if (layer_idx + 1) in self.aux_hidden_state_layers:
                if self._aux_from_next_attn_res(layer_idx, prefix_sum, residual):
                    # Appended once the next AttnRes call has written it.
                    assert prefix_sum is not None
                    aux_dst = torch.empty_like(prefix_sum)
                    continue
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

        # hidden_states is None when the last layer's MoE added its output into
        # the AttnRes prefix (sm107_specialized prefill dataflow C).
        assert hidden_states is not None or prefix_sum is not None
        assert residual is not None
        if not get_pp_group().is_last_rank:
            if prefix_sum is not None:
                hidden_states = (
                    prefix_sum.clone()
                    if hidden_states is None
                    else hidden_states + prefix_sum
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
            hidden_states = self._final_attn_res(
                prefix_sum, hidden_states, residual, prefix_out=aux_dst
            )
            if aux_dst is not None:  # the last layer is an aux layer
                aux_hidden_states.append(aux_dst)
                aux_dst = None
        else:
            assert hidden_states is not None
            hidden_states = hidden_states + residual

        local_aux = (
            bool(aux_hidden_states)
            and self.use_sequence_parallel
            and self.drafter_takes_local_aux
            and sp_local_aux.use_local_aux(full_num_tokens)
        )
        if local_aux:
            # The drafter projects the aux states on their sequence shards
            # (ops/sp_local_aux.py): gather the final hidden states only.
            hidden_states = sp_all_gather(hidden_states)[:full_num_tokens]
            aux_hidden_states = sp_local_aux.SequenceShardedAux(
                aux_hidden_states, full_num_tokens
            )
        elif self.use_sequence_parallel:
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
        mega_moe_formats = {
            module.experts.weight_format
            for module in self.modules()
            if isinstance(module, KimiMoE) and module.use_sm107_mega_moe
        }
        if len(mega_moe_formats) > 1:
            raise NotImplementedError(
                "Kimi K3 SM107 MegaMoE layers with different expert formats: "
                f"{sorted(f.name for f in mega_moe_formats)}."
            )
        if self.config.is_moe and use_mega_moe:
            expert_params_mapping = make_kimi_k3_mega_moe_expert_params_mapping(
                self.config.num_experts,
                next(iter(mega_moe_formats), MEGA_MOE_MXFP4),
            )
        elif self.config.is_moe:
            # Params for weights, fp8 weight scales, fp8 activation scales
            # (param_name, weight_name, expert_id, shard_id)
            expert_params_mapping = fused_moe_make_expert_params_mapping(
                self,
                ckpt_gate_proj_name="w1",
                ckpt_down_proj_name="w2",
                ckpt_up_proj_name="w3",
                num_experts=self.config.num_experts,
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
            if experts_unpacked and name.endswith(".weight_packed"):
                name = name.replace(".weight_packed", ".weight")

            spec_layer = get_spec_layer_idx_from_weight_name(self.config, name)
            if spec_layer is not None:
                continue  # skip spec decode layers for main model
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
        if self.use_sm107_mega_moe:
            _dense_dwdp().loaded()
        return loaded_params


class KimiLinearForCausalLM(
    nn.Module,
    HasInnerState,
    SupportsPP,
    MixtureOfExperts,
    IsHybrid,
    SupportsEagle3,
    SupportsReplaySSM,
    SpecDecodeVerifier,
):
    """Opts in to `SpecDecodeVerifier`: `verify_greedy` / `verify_sampled` return
    None (the stock logits + rejection sampler) unless the specialized decode built
    its vocabulary-sharded verification (`build_specialized_decode`: Rubin, DSpark)."""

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
            if self.model.use_sm107_mega_moe:
                _dense_dwdp().shard_table(self.lm_head.weight)
        else:
            self.lm_head = PPMissingLayer()
        if self.model.use_sm107_mega_moe:
            _dense_dwdp().log_construction()
        enable_kimi_k3_low_latency_gemm(self, self.model_config.dtype)
        logit_scale = getattr(self.config, "logit_scale", 1.0)
        self.logits_processor = LogitsProcessor(
            self.config.vocab_size, scale=logit_scale
        )
        # decode_backend=latency_specialized: a specialized decode executor over
        # self.model, built by the model state once the weights are loaded.
        self.specialized_decode_config = specialized_decode_config(vllm_config)
        if self.specialized_decode_config is not None:
            # Before any kernel with a poll loop is traced (debug option, off by
            # default: the served steps run unguarded).
            from .k31_spin_guard import set_spin_guard

            set_spin_guard(self.specialized_decode_config.spin_guard)
        self.specialized_decode: SpecializedDecode | None = None
        # K3.1 DSA under DCP (build_specialized_decode): DcpExchange and the DSA
        # sparse core, None where they do not run.
        self.dcpx: Any = None
        self.dsa_core: Any = None
        # The vocabulary-sharded logits and verification of verify_greedy /
        # verify_sampled (runtime.verify, runtime.sampled_verify; built with the
        # specialized decode on Rubin when speculating).
        self.verify_logits: Any = None
        self.sampled_verify: Any = None
        # The final norm is applied in compute_logits unless the specialized decode
        # applies it in forward.
        self.needs_norm_in_logits = True
        # prefill_backend=sm107_specialized on a single-rank (DCP 1) sm_107
        # instance: the selective prefill indexer's layout copies are enqueued at
        # the start of each step's forward (indexer_step.prefetch_host).
        self.prefill_indexer_prefetch = (
            prefill_glue.selected(vllm_config)
            and vllm_config.parallel_config.decode_context_parallel_size == 1
            and current_platform.is_device_capability(107)
        )
        if self.model.use_sm107_mega_moe:
            self._init_moe_metadata()
        else:
            self.set_moe_parameters(vllm_config)

    def set_moe_parameters(self, vllm_config: VllmConfig) -> None:
        """Register the MegaMoE layers with EPLB (`MixtureOfExperts`).

        Only with `--enable-eplb`: without it the model reports no MoE layers, as
        before, so nothing else treats it as an EPLB model. (The SM107 MegaMoE
        registers through `_init_moe_metadata` instead.)
        """
        parallel_config = vllm_config.parallel_config
        self.num_expert_groups = 1
        self.moe_layers = []
        self.moe_mlp_layers = []
        example: KimiMoE | None = None
        if parallel_config.enable_eplb:
            for layer in self.model.layers:
                mlp = getattr(layer, "mlp", None)
                if isinstance(mlp, KimiMoE) and mlp.registers_with_eplb:
                    example = mlp
                    self.moe_mlp_layers.append(mlp)
                    self.moe_layers.append(mlp.experts)
        self.num_moe_layers = len(self.moe_layers)
        if parallel_config.enable_eplb and example is None:
            logger.warning_once(
                "--enable-eplb has no effect on Kimi K3 without MegaMoE layers "
                "(--moe-backend deep_gemm_mega_moe)."
            )
        if example is not None and parallel_config.enable_elastic_ep:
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

    def _init_moe_metadata(self) -> None:
        """MixtureOfExperts attributes for EPLB over the SM107 MegaMoE routed experts
        (`Sm107MegaMoEExperts`: EPLB moves their kernel-layout rows in place). Other
        MoE backends of this model register through `set_moe_parameters`."""
        from vllm.model_executor.layers.fused_moe.flashinfer_moe_ep_sm107.experts import (  # noqa: E501
            Sm107MegaMoEExperts,
        )

        self.moe_layers = [
            m for m in self.model.modules() if isinstance(m, Sm107MegaMoEExperts)
        ]
        self.num_moe_layers = len(self.moe_layers)
        self.expert_weights = []
        self.num_expert_groups = getattr(self.config, "num_expert_group", 1) or 1
        self.num_shared_experts = getattr(self.config, "num_shared_experts", 0) or 0
        if not self.moe_layers:
            self.num_logical_experts = self.num_physical_experts = 0
            self.num_local_physical_experts = self.num_routed_experts = 0
            self.num_redundant_experts = 0
            return
        first = self.moe_layers[0]
        self.num_logical_experts = first.num_logical_experts
        self.num_physical_experts = first.num_experts
        self.num_local_physical_experts = first.num_local_experts
        self.num_routed_experts = first.num_logical_experts
        self.num_redundant_experts = first.num_redundant_experts

    @property
    def eplb_packs_per_rank(self) -> int:
        """EPLB balance units per GPU (this rank's view; EPLB agrees the MIN over the
        EP group): 2 when every SM107 MegaMoE layer splits its local experts by die
        (`die_streams`: local slots `[0, L/2)` run by die 0's SMs, `[L/2, L)` by die
        1's, whether or not the weights were homed die-locally), so that a
        rank-balanced placement cannot still overload one die; else 1."""
        layers = getattr(self, "moe_layers", None) or []
        if layers and all(getattr(m, "die_streams", False) for m in layers):
            return 2
        return 1

    def update_physical_experts_metadata(
        self, num_physical_experts: int, num_local_physical_experts: int
    ) -> None:
        # Only elastic EP changes the physical expert count; neither MegaMoE
        # (DeepGEMM: rejected by set_moe_parameters; SM107) supports it.
        raise NotImplementedError(
            "Kimi K3 MegaMoE layers cannot change their physical expert count."
        )

    def build_specialized_decode(self) -> None:
        from .dsa_kernels.dcp_exchange.decode import build as build_dcpx
        from .dsa_kernels.dsa_core.decode import build as build_dsa_core
        from .specialized_decode.runtime.decode import SpecializedDecode

        # K3.1 DSA decode under DCP (each on by policy where it can run, logged
        # otherwise): DcpExchange, the NCCL-free DCP top-k that also hooks the
        # stock indexer op and sparse MLA layer (collective: every rank builds it
        # here, in the same order), then the DSA sparse core, which the DSA
        # layers' PreparedDsa picks up from their indexers.
        self.dcpx = build_dcpx(self.model, self.vllm_config)
        self.dsa_core = build_dsa_core(self.model, self.specialized_decode_config)
        self.specialized_decode = SpecializedDecode(
            self.model, self.specialized_decode_config
        )
        # From here on forward() returns normalized hidden states on every step: the
        # specialized decode's last AttnRes applies the norm, and forward() applies it
        # to each step that falls back to the stock forward (prefills, larger batches,
        # PIECEWISE steps).
        self.needs_norm_in_logits = False
        from .specialized_decode.runtime.verify import VerifyArgmax

        self.verify_logits = VerifyArgmax.build(self.vllm_config, self)
        if self.verify_logits is not None:  # Rubin, speculating
            from .specialized_decode.runtime.sampled_verify import SampledVerify
            from .specialized_decode.runtime.warmup import warm_sampling

            self.sampled_verify = SampledVerify.build(self.vllm_config, self)
            # Compile the verification kernels now (every rank together), not at
            # the first decode step.
            warm_sampling(self.vllm_config, self)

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
        if self.prefill_indexer_prefetch and is_forward_context_available():
            from .specialized_prefill import indexer_step

            indexer_step.prefetch_host(get_forward_context().attn_metadata)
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

    def enable_sp_local_aux(self) -> None:
        """Hand an aux-state drafter its aux states as sequence shards on large
        eager SP steps (ops/sp_local_aux.py; the speculator opts in at load). The
        sm107_specialized prefill only; stock keeps the packed gather."""
        if not prefill_glue.selected(self.vllm_config):
            return
        self.model.drafter_takes_local_aux = True
        if self.model.use_sequence_parallel:
            logger.info_once("The drafter projects sequence-shard aux states.")

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        # The model's final norm is applied here (not at the end of forward) so
        # that the pre-norm hidden states can be fed to the MTP draft model.
        if self.needs_norm_in_logits:
            hidden_states = self.model.norm(hidden_states, None)
        return self.logits_processor(self.lm_head, hidden_states)

    def verify_greedy(
        self, hidden_states: torch.Tensor, **kwargs: Any
    ) -> torch.Tensor | None:
        """`compute_logits(hidden_states).argmax(-1)` exactly (the lowest index among
        equal maxima) without gathering the full-vocabulary logits; every TP rank
        calls it together. None: no fast path for this call (nothing launched)."""
        if self.verify_logits is None:
            return None
        if self.needs_norm_in_logits:
            hidden_states = self.model.norm(hidden_states, None)
        return self.verify_logits.top_tokens(
            self.logits_processor, self.lm_head, hidden_states
        )

    def verify_sampled(
        self, hidden_states: torch.Tensor, num_speculative_steps: int, **kwargs: Any
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """`RejectionSampler.rejection_sample`'s result for a decode batch of greedy
        and temperature-1 requests with `num_speculative_steps` drafts each, from
        this rank's shard of the target logits (`runtime.sampled_verify`); every TP
        rank calls it together. None: no fast path for this call (nothing
        launched)."""
        verify = self.sampled_verify
        if (
            verify is None
            or self.verify_logits is None
            or not verify.takes(hidden_states.shape[0])
        ):
            return None
        if self.needs_norm_in_logits:
            hidden_states = self.model.norm(hidden_states, None)
        logits = self.verify_logits.shard_logits(
            self.logits_processor, self.lm_head, hidden_states
        )
        return verify.run(logits, num_speculative_steps, **kwargs)

    def restrict_local_expert_ids(self, local_expert_ids: Any) -> Any:
        """Loader hook: skip the expert weights this rank does not hold."""
        return _restrict_local_expert_ids(self, local_expert_ids)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights)

    def _prepare_sm107_megamoe(self) -> None:
        from vllm.model_executor.layers.fused_moe.flashinfer_moe_ep_sm107.experts import (  # noqa: E501
            prepare_sm107_megamoe,
        )

        # Kernel-layout experts (each layer converted itself already, except under
        # expert DWDP) and the EP group's collective warmup, before any forward
        # (profile run, CUDA graph capture).
        prepare_sm107_megamoe(self.model)

    def process_weights_after_loading(self) -> None:
        """The specialized decode is built after the first load and keeps copies
        derived from the weights; refresh them after a reload."""
        self._sm107_weight_transforms()
        # The specialized decode packs the DSA projections its own way.
        pack_dsa = self.specialized_decode_config is None
        prefill_worker = prefill_glue.prefill_worker(self.vllm_config)
        counts = {"packed_moe": 0, "fused_situ": 0, "fused_conv": 0}

        def prepare_layer(layer: nn.Module) -> None:
            """One decoder layer's weight transforms (under the non-expert DWDP, in
            the layer's load window: dense_dwdp.install): the DSA projections'
            packing (under the non-expert DWDP only; otherwise packed up front),
            the TP1 MegaMoE's packed MXFP8 GEMMs, then the prefill-worker fused
            GEMMs of the MoE layers that did not pack."""
            # The MXFP8 producer / consumer decisions read the processed linears
            # (deferred to this window under the non-expert DWDP) and the MoE
            # packing: decide them again from here.
            _reset_mxfp8_decisions(layer)
            for module in layer.modules():
                if pack_dsa and dense_window and isinstance(module, KimiK3DSAAttention):
                    module.pack_projections()
                if isinstance(module, KimiMoE):
                    module.pack_projections()
                    counts["packed_moe"] += module._packed_moe is not None
            _reset_mxfp8_decisions(layer)
            if prefill_worker:
                self._sm107_prefill_layer_transforms(layer, counts)

        sm107 = any(
            isinstance(module, KimiMoE) and module.use_sm107_mega_moe
            for module in self.model.modules()
        )
        dense = _dense_dwdp() if sm107 else None
        dense_window = dense is not None and dense.edwdp.dense_enabled()
        if not dense_window:
            for module in self.model.modules() if pack_dsa else ():
                if isinstance(module, KimiK3DSAAttention):
                    module.pack_projections()
        # Expert DWDP (two engines): the non-expert DWDP goes first, so no die holds
        # the full non-expert copy and every expert half at once.
        experts_late = dense is not None and dense.edwdp.get() is not None
        if sm107 and not experts_late:
            self._prepare_sm107_megamoe()
        # The per-layer transforms, under the non-expert DWDP each in its layer's
        # load window (every layer's weights are whole there).
        if dense is not None:
            dense.install(
                self.model.layers,
                self.model.start_layer,
                self.model.end_layer,
                prepare_layer,
            )
        else:
            for layer in self.model.layers[
                self.model.start_layer : self.model.end_layer
            ]:
                prepare_layer(layer)
        if counts["packed_moe"]:
            logger.info_once(
                "Kimi K3: %d MoE layers run the packed MXFP8 shared/latent GEMMs.",
                counts["packed_moe"],
            )
        if counts["fused_situ"] or counts["fused_conv"]:
            logger.info_once(
                "Kimi K3 prefill: %d shared experts on the SiTU + MXFP8 gate_up "
                "GEMM, %d KDA layers on the in_proj conv GEMM.",
                counts["fused_situ"],
                counts["fused_conv"],
            )
        if experts_late:
            self._prepare_sm107_megamoe()
        if self.specialized_decode is not None:
            self.specialized_decode.process_weights_after_loading()

    def _sm107_weight_transforms(self) -> None:
        """sm107_specialized (prefill or decode): the online-MXFP8 linears'
        per-call kernel dispatch on SM107, the prefill BF16 GEMMs' pinned
        cuBLASLt tactics, and the fused MXFP8 activation producers' builds.
        Nothing changes without the backend."""
        if not mxfp8_selected(self.vllm_config):
            return
        from .mxfp8 import enable_kimi_k3_mxfp8_dispatch

        if switched := enable_kimi_k3_mxfp8_dispatch(self):
            logger.info_once(
                "Kimi K3: %d online MXFP8 linears use the CuTe DSL (<= 16 rows) / "
                "cuBLASLt MXFP8 dispatch.",
                switched,
            )
        if prefill_glue.selected(self.vllm_config):
            from .specialized_prefill import gemm_tactics

            if pinned := gemm_tactics.enable(self):
                logger.info_once(
                    "Kimi K3: %d BF16 linears use pinned cuBLASLt tactics at "
                    ">= %d rows.",
                    pinned,
                    gemm_tactics.MIN_ROWS,
                )
        if any(
            takes_mxfp8_activation(m)
            for m in self.modules()
            if isinstance(m, LinearBase)
        ):
            # Build the fused MXFP8 activation producers at load, not mid-step.
            mxfp8_act.warmup()
            if any(
                cast(KimiDecoderLayer, layer)._attn_res_mxfp8_capability()
                for layer in self.model.layers
                if isinstance(layer, KimiDecoderLayer)
            ):
                from .specialized_prefill import attn_res_lp, attn_res_mxfp8

                attn_res_mxfp8.warmup()
                attn_res_lp.warmup()
            logger.info_once(
                "Kimi K3: online-MXFP8 projections take fused MXFP8 activations."
            )

    def _sm107_prefill_layer_transforms(
        self, layer: nn.Module, counts: dict[str, int]
    ) -> None:
        """sm107_specialized prefill workers (KV producers), one decoder layer (in
        its load window under the non-expert DWDP): the shared expert's gate_up
        GEMM with the SiTU + MXFP8 epilogue (not on the GEMM-RS/AR, sequence-
        parallel or token-shard paths, which read the un-interleaved gate_up rows;
        not beside a concurrent SM-capped MegaMoE (`_shared_overlap`: the
        persistent full-grid GEMM is not capped to the reserved SMs); not on a
        packed MoE), and the KDA q|k|v in_proj GEMM with the conv + SiLU in its
        epilogue, at every layout whose shape the kernel supports
        (kda_conv_in_proj.unsupported_reason)."""
        from .specialized_prefill import kda_conv_in_proj, shared_situ

        for module in layer.modules():
            if (
                isinstance(module, KimiMoE)
                and not module._shared_overlap
                and not module.moe_token_shard
                and module._packed_moe is None
                and isinstance(module.shared_experts, KimiMLP)
                and not module.shared_experts.shard_sequence_parallel
                and module.shared_experts.gemm_rs_ar is None
                and shared_situ.supported(module.shared_experts)
            ):
                situ = shared_situ.PrefillSharedSitu(module.shared_experts)
                situ.prepare()
                module.shared_experts._prefill_situ = situ
                counts["fused_situ"] += 1
            if isinstance(module, KimiK3DeltaAttention):
                reason = kda_conv_in_proj.unsupported_reason(module)
                if reason is not None:
                    logger.info_once(
                        "Kimi K3: prefill KDA in_proj keeps the separate conv: %s",
                        reason,
                    )
                    continue
                conv_in_proj = kda_conv_in_proj.PrefillKdaConvInProj(module)
                conv_in_proj.prepare(self.vllm_config.scheduler_config.max_num_seqs)
                module._prefill_conv_in_proj = conv_in_proj
                counts["fused_conv"] += 1


def _reset_mxfp8_decisions(layer: nn.Module) -> None:
    """Drop the cached per-module MXFP8 producer / consumer decisions of one
    decoder layer (`KimiMLP._fused_act_quant`, `KimiMoE._fused_input_quant` /
    `_resid_capable`, the routed output norm's `_fused_norm_quant`, the decoder
    layer's AttnRes MXFP8 and dataflow-C capabilities): they are decided again
    on first use."""
    for module in layer.modules():
        if isinstance(module, KimiMLP):
            module.__dict__.pop("_fused_act_quant", None)
        elif isinstance(module, KimiMoE):
            module.__dict__.pop("_fused_input_quant", None)
            module.__dict__.pop("_resid_capable", None)
        elif isinstance(module, KimiRoutedOutputTransform):
            module._fused_norm_quant = None
        elif isinstance(module, KimiDecoderLayer):
            for name in ("_attn_res_mxfp8_caps", "_resid_attn_cap", "_resid_mlp_cap"):
                module.__dict__.pop(name, None)


def _restrict_local_expert_ids(model: nn.Module, local_expert_ids: Any) -> Any:
    """Loader hook (`DefaultModelLoader`): the EP expert filter narrowed to what the
    SM107 MegaMoE layers hold (redundant slots, expert DWDP halves); unchanged on
    every other path."""
    if not any(
        isinstance(m, KimiMoE) and m.use_sm107_mega_moe for m in model.modules()
    ):
        return local_expert_ids
    from vllm.model_executor.layers.fused_moe.flashinfer_moe_ep_sm107.experts import (
        restrict_local_expert_ids,
    )

    return restrict_local_expert_ids(model, local_expert_ids)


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
    SpecDecodeVerifier,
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

    def verify_greedy(
        self, hidden_states: torch.Tensor, **kwargs: Any
    ) -> torch.Tensor | None:
        return self.language_model.verify_greedy(hidden_states, **kwargs)

    def verify_sampled(
        self, hidden_states: torch.Tensor, num_speculative_steps: int, **kwargs: Any
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        return self.language_model.verify_sampled(
            hidden_states, num_speculative_steps, **kwargs
        )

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

    def enable_sp_local_aux(self) -> None:
        enable = getattr(self.language_model, "enable_sp_local_aux", None)
        if enable is not None:
            enable()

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

    def restrict_local_expert_ids(self, local_expert_ids: Any) -> Any:
        """Loader hook: skip the expert weights this rank does not hold."""
        return _restrict_local_expert_ids(self, local_expert_ids)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
