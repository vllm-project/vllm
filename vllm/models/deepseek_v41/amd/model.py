# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import typing
from collections.abc import Callable, Iterable
from functools import partial
from itertools import islice

import numpy as np
import regex as re
import torch
import torch.nn as nn

import vllm.envs as envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import VllmConfig
from vllm.distributed import (
    get_pcp_group,
    get_pp_group,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.forward_context import (
    get_forward_context,
    in_piecewise_cudagraph,
    is_forward_context_available,
)
from vllm.logger import init_logger
from vllm.model_executor.kernels.mhc.triton import MHC_POST_COLLAPSE_RMS_NORM_KERNEL
from vllm.model_executor.layers.fused_moe import (
    fused_moe_make_expert_params_mapping,
)
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mhc import (
    HAS_AITER_MHC,
    HAS_AITER_MHC_FUSED_POST_PRE_DELAYED_RMS_NORM,
    MHCPostOp,
    MHCPreDelayedOp,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    MixtureOfExperts,
    SupportsEagle3,
    SupportsLoRA,
    SupportsPP,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    WeightsMapper,
    extract_layer_index,
    is_pp_missing_parameter,
    make_layers,
    maybe_prefix,
)
from vllm.model_executor.utils import refill_derived
from vllm.model_executor.warmup.rocm_mhc_pre_mix_warmup import MHC_PRE_MIX_KERNEL
from vllm.models.common.ops.sequence_parallel import (
    sp_all_gather,
    sp_padding_mask,
    sp_reduce_scatter,
    sp_shard,
)
from vllm.models.deepseek_v4.amd.mega_moe import finalize_mega_moe_weights
from vllm.models.deepseek_v4.amd.model import (
    DeepseekV4MoE as DeepseekV4MoEBase,
)
from vllm.models.deepseek_v4.amd.model import takes_rocm_mxfp8_input
from vllm.models.deepseek_v4.common.spec_decode import needs_mtp_hidden_buffer
from vllm.models.deepseek_v41.amd import akr_draft, akr_hooks, akr_mhc, akr_moe
from vllm.models.deepseek_v41.amd.engram import RocmEngram
from vllm.models.deepseek_v41.amd.mhc import (
    MHC_OVERLAP_MAX_TOKENS,
    MHC_SEAM_MIN_TOKENS,
    MHCOverlapStream,
    mhc_pre_delayed_mxfp8,
    mhc_pre_delayed_overlap,
    mhc_pre_delayed_seam,
    supports_mhc_overlap,
    supports_mhc_seam,
)
from vllm.models.deepseek_v41.amd.mono import glue
from vllm.models.deepseek_v41.amd.mono_decode import (
    MonoDecodeLayer,
    link_layers,
)
from vllm.models.deepseek_v41.amd.mono_decode import flush as mono_flush
from vllm.models.deepseek_v41.amd.rocm import DeepseekV41ROCMAiterMLAAttention
from vllm.models.deepseek_v41.attention import DeepseekV4Attention
from vllm.models.deepseek_v41.decoder_replay_layers import DecoderReplayLayers
from vllm.platforms.rocm import on_gfx942
from vllm.sequence import IntermediateTensors
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.worker.ubatching import dbo_current_ubatch_id

from ..common.engram import (
    Engram,
    EngramLayout,
    NgramHashState,
    can_share_engram_tables,
    gather_engram_hashes,
)
from ..common.mm_preprocess import IMAGE_SENTINEL_BASE_ID, image_sentinel_mask

if typing.TYPE_CHECKING:
    from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWAMetadata

logger = init_logger(__name__)

# DeepSeek-V4.1-Flash-1214 routes non-BOS tokens into these experts — a 22
# expert "BOS spine" across layers 15-37 — which collapses the next-token
# distribution to the BOS-only prior on short prompts.
# VLLM_DSV41_NON_BOS_EXPERT_GUARD masks their routing bias on every row but the
# sequence-start BOS row, which must keep the pristine bias. The layer-36 /
# expert-370 pair is deliberately absent. Port of sglang PR #58929; the defect
# is checkpoint-level (vLLM issues #70767, #74618).
_DSV41_1214_NON_BOS_EXPERT_MASK: dict[int, tuple[int, ...]] = {
    15: (355,),
    16: (3,),
    18: (147,),
    20: (180,),
    21: (320,),
    22: (121,),
    23: (268,),
    24: (339,),
    25: (244,),
    26: (170,),
    27: (223,),
    28: (7,),
    29: (18, 243),
    30: (50,),
    31: (370,),
    33: (332,),
    34: (344,),
    35: (282, 316, 364),
    37: (290,),
}
_NON_BOS_MASK_PENALTY = -10000.0

# A 1214 checkpoint in the path, as a standalone number: not 11214 or 12140.
_DSV41_1214_NAME_RE = re.compile(r"(?:^|[^0-9])1214(?:$|[^0-9])")


def _apply_dsv41_non_bos_guard(model: nn.Module) -> None:
    """Mask the DeepSeek-V4.1-Flash-1214 BOS-spine experts' routing bias.

    The masks are derived weights, not checkpoint state: each guarded layer's
    gate gets `bias_non_bos` (the correction bias with the spine experts'
    entries penalized) and `bias_alt` (the pristine bias), and the per-row
    router picks between them by token id. Both are plain tensors on the gate
    (never Parameters: a second registration of one would corrupt loading) and
    are read via `getattr`, so an absent attribute means the guard is off.

    Test configs sharing the 40-layer / 384-expert shape are why "auto" also
    requires the checkpoint path to name 1214.
    """
    if envs.VLLM_DSV41_NON_BOS_EXPERT_GUARD.strip().lower() in (
        "",
        "0",
        "false",
        "off",
    ):
        return
    config = model.config
    if (
        getattr(config, "num_hidden_layers", 0) != 40
        or getattr(config, "n_routed_experts", 0) != 384
    ):
        logger.info_once(
            "dsv41 non-BOS expert guard: skipped, config is not 40 layers x 384 experts"
        )
        return
    if not getattr(model, "use_mega_moe", False):
        # Only the MegaMoE routed path reads bias_non_bos / bias_alt. Say so
        # rather than serve the spine experts while claiming to guard them.
        logger.warning_once(
            "dsv41 non-BOS expert guard: only the aiter_mega_moe routed path "
            "implements it; guard left off"
        )
        return
    if envs.VLLM_DSV41_NON_BOS_EXPERT_GUARD.strip().lower() == "auto":
        name = getattr(config, "_name_or_path", "") or getattr(
            config, "name_or_path", ""
        )
        if not _DSV41_1214_NAME_RE.search(str(name)):
            logger.info_once(
                "dsv41 non-BOS expert guard: skipped, checkpoint path %r is not "
                "a 1214 checkpoint",
                name,
            )
            return

    masked = 0
    for layer_id, expert_ids in _DSV41_1214_NON_BOS_EXPERT_MASK.items():
        if not model.start_layer <= layer_id < model.end_layer:
            continue
        gate = model.layers[layer_id - model.start_layer].ffn.gate
        bias = gate.e_score_correction_bias
        if bias is None or bias.numel() != 384:
            logger.warning_once(
                "dsv41 non-BOS expert guard: layer %d has no 384-expert "
                "correction bias; left unguarded",
                layer_id,
            )
            continue
        idx = torch.tensor(expert_ids, dtype=torch.long, device=bias.device)
        masked_bias = bias.clone()
        masked_bias.index_fill_(0, idx, _NON_BOS_MASK_PENALTY)
        gate.bias_non_bos = masked_bias
        # A plain tensor: the Parameter would register a second time on the
        # gate and be loaded/processed twice.
        gate.bias_alt = bias.detach()
        gate.guard_token_id = 0
        if gate.bias_vl is not None:
            vl = gate.bias_vl
            masked_vl = vl.clone()
            masked_vl.index_fill_(0, idx, _NON_BOS_MASK_PENALTY)
            gate.bias_vl_non_bos = masked_vl
        masked += 1
    logger.info_once(
        "dsv41 non-BOS expert guard: masked the BOS-spine experts' routing bias "
        "on %d of %d layers on this rank",
        masked,
        len(_DSV41_1214_NON_BOS_EXPERT_MASK),
    )


class DeepseekV4MoE(DeepseekV4MoEBase):
    # TODO: revert once https://github.com/ROCm/aiter/pull/6598 is in the
    # pinned AITER; with the padding set, its FlyDSL MoE can output NaN.
    experts_intermediate_pad = 0
    supports_eplb = True

    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
        use_sequence_parallel: bool = False,
    ):
        config = vllm_config.model_config.hf_config
        n_routed_experts = config.n_routed_experts
        n_activated_experts = config.num_experts_per_tok
        if extract_layer_index(prefix) >= config.num_hidden_layers:
            n_routed_experts = (
                getattr(config, "dspark_n_routed_experts", 0) or n_routed_experts
            )
            n_activated_experts = (
                getattr(config, "dspark_num_experts_per_tok", 0) or n_activated_experts
            )
        # The reused ROCm V4 MoE reads expert counts from the HF config. Draft
        # layers use V4.1's smaller DSpark expert set, so temporarily expose
        # the per-layer counts while constructing the module, then restore the
        # shared config for the remaining backbone layers.
        old_routed = config.n_routed_experts
        old_activated = config.num_experts_per_tok
        old_hash_layers = getattr(config, "num_hash_layers", None)
        config.n_routed_experts = n_routed_experts
        config.num_experts_per_tok = n_activated_experts
        config.num_hash_layers = 0
        try:
            super().__init__(vllm_config, prefix=prefix)
        finally:
            config.n_routed_experts = old_routed
            config.num_experts_per_tok = old_activated
            if old_hash_layers is None:
                delattr(config, "num_hash_layers")
            else:
                config.num_hash_layers = old_hash_layers

        # The V4.1 checkpoint contains a second per-expert routing bias for
        # image sentinel tokens.  The reused ROCm V4 MoE predates this field,
        # so register it here and attach the same Parameter to the router,
        # matching the CUDA V4.1 implementation.  Text tokens continue to use
        # e_score_correction_bias.
        self.gate.bias_vl = None
        self.image_sentinel_lo = 0
        if getattr(config, "vision_n_layers", 0) > 0:
            self.gate.bias_vl = nn.Parameter(
                torch.empty(self.n_routed_experts, dtype=torch.float32),
                requires_grad=False,
            )
            self.image_sentinel_lo = IMAGE_SENTINEL_BASE_ID
            if not self.use_mega_moe:
                self.experts.router.bias_vl = self.gate.bias_vl
                self.experts.router.image_sentinel_lo = self.image_sentinel_lo
        # Expose the MixtureOfExperts protocol fields expected by the V4.1
        # outer model. MegaMoE sets them with its EPLB layout; the fused-MoE
        # path has no redundant copies.
        if not self.use_mega_moe:
            if vllm_config.parallel_config.enable_eplb:
                raise NotImplementedError(
                    "DeepSeek V4.1 on ROCm supports EPLB only with "
                    "--moe-backend aiter_mega_moe."
                )
            self.n_logical_experts = self.n_routed_experts
            self.n_physical_experts = self.n_routed_experts
            self.n_local_physical_experts = self.n_local_experts
            self.n_redundant_experts = 0
        # Under --monokernel on gfx942, decode steps too large for the mono
        # decode layer run this block on the large-step kernels
        # (`largestep.moe`, built after the weights load). The gate needs the
        # mono decode layer's routed-expert copies, so MegaMoE never takes it.
        self.largestep = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        x_quant: QuantizedActivation | None = None,
    ) -> torch.Tensor:
        ls = self.largestep
        if ls is not None and ls.takes(hidden_states):
            return ls.forward(self, hidden_states, input_ids)
        return super().forward(hidden_states, input_ids, x_quant)


def _select_dsv4_attn_cls(vllm_config: VllmConfig) -> type[DeepseekV4Attention]:
    """Pick the ROCm sparse-MLA implementation for DeepSeek V4.1."""
    backend = vllm_config.attention_config.backend
    if backend is not None and backend not in (
        AttentionBackendEnum.ROCM_FLASHMLA_SPARSE_DSV4,
        AttentionBackendEnum.ROCM_FLASHMLA_SPARSE_DSV41,
    ):
        raise ValueError(
            f"{backend.name} is not supported for DeepSeek V4.1 on ROCm; "
            "use ROCM_FLASHMLA_SPARSE_DSV41."
        )
    if backend is AttentionBackendEnum.ROCM_FLASHMLA_SPARSE_DSV4:
        # TODO: Remove DSV4 compatibility after a deprecation period.
        logger.warning_once(
            "ROCM_FLASHMLA_SPARSE_DSV4 is deprecated for DeepSeek V4.1 "
            "and will be removed in a future release. "
            "Use ROCM_FLASHMLA_SPARSE_DSV41 instead."
        )
    return DeepseekV41ROCMAiterMLAAttention


def _validate_pcp_config(vllm_config: VllmConfig) -> None:
    parallel_config = vllm_config.parallel_config
    if parallel_config.prefill_context_parallel_size <= 1:
        return
    if (
        parallel_config.pipeline_parallel_size != 1
        or parallel_config.data_parallel_size != 1
        or parallel_config.decode_context_parallel_size != 1
        or parallel_config.use_ubatching
        or vllm_config.speculative_config is not None
        or vllm_config.kv_transfer_config is not None
        or vllm_config.cache_config.enable_prefix_caching
        or vllm_config.kernel_config.moe_backend == "aiter_mega_moe"
        or vllm_config.kernel_config.monokernel
    ):
        raise NotImplementedError(
            "DeepSeek-V4.1 PCP on ROCm currently requires PP=DP=DCP=1, with no "
            "microbatching, speculative decoding, KV transfer, prefix caching, "
            "MegaMoE, or monokernel."
        )


def _use_sequence_parallel(vllm_config: VllmConfig) -> bool:
    # The ROCm fused-MoE path currently uses ordinary tensor/expert parallel.
    return False


class DeepseekV4DecoderLayer(nn.Module):
    # amd_kernels mHC routes of this layer (akr_mhc), set in __init__
    akr_mhc: "akr_mhc.AkrMhc | None" = None

    def __init__(
        self,
        vllm_config,
        prefix,
        topk_indices_buffer: torch.Tensor | None = None,
        aux_stream_list: list[torch.cuda.Stream] | None = None,
        candidate_block_buffer: torch.Tensor | None = None,
        engram_layout: EngramLayout | None = None,
        mhc_overlap: MHCOverlapStream | None = None,
    ):
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.hidden_size = config.hidden_size
        self.mhc_overlap = mhc_overlap
        self.use_sequence_parallel = _use_sequence_parallel(vllm_config)

        self.engram: Engram | None = None
        if engram_layout is not None:
            layer_id = extract_layer_index(prefix)
            if layer_id in engram_layout.layer_ids:
                self.engram = RocmEngram(
                    config,
                    vllm_config.quant_config,
                    engram_layout,
                    engram_layout.layer_ids.index(layer_id),
                    use_sequence_parallel=self.use_sequence_parallel,
                    prefix=f"{prefix}.engram",
                )

        self.rms_norm_eps = config.rms_norm_eps
        self.attn = _select_dsv4_attn_cls(vllm_config)(
            vllm_config,
            prefix=f"{prefix}.attn",
            topk_indices_buffer=topk_indices_buffer,
            aux_stream_list=aux_stream_list,
            candidate_block_buffer=candidate_block_buffer,
        )
        if self.use_sequence_parallel:
            self.attn.wo_b.reduce_results = False
        self.ffn = DeepseekV4MoE(
            vllm_config,
            prefix=f"{prefix}.ffn",
            use_sequence_parallel=self.use_sequence_parallel,
        )

        self.attn_norm = RMSNorm(self.hidden_size, self.rms_norm_eps)
        self.ffn_norm = RMSNorm(self.hidden_size, self.rms_norm_eps)
        self.hc_mult = config.hc_mult
        self.hc_sinkhorn_iters = config.hc_sinkhorn_iters
        self.hc_eps = config.hc_eps
        self.hc_post_alpha = 2.0
        mix_hc = (2 + self.hc_mult) * self.hc_mult
        hc_dim = self.hc_mult * self.hidden_size
        self.hc_attn_fn = nn.Parameter(
            torch.empty(
                (mix_hc, hc_dim),
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.hc_attn_fn_broadcast: torch.Tensor | None = None
        self.hc_ffn_fn = nn.Parameter(
            torch.empty(
                (mix_hc, hc_dim),
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.hc_attn_base = nn.Parameter(
            torch.empty(
                mix_hc,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.hc_ffn_base = nn.Parameter(
            torch.empty(
                mix_hc,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.hc_attn_scale = nn.Parameter(
            torch.empty(
                3,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.hc_ffn_scale = nn.Parameter(
            torch.empty(
                3,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.mhc_pre_delayed = MHCPreDelayedOp()
        self.mhc_post = MHCPostOp()
        if mhc_overlap is not None:
            MHC_POST_COLLAPSE_RMS_NORM_KERNEL.register_warmup(
                hidden_size=self.hidden_size, weight_dtype=self.ffn_norm.weight.dtype
            )
        # Where aiter's fused seam kernel runs (gfx950), it folds the following
        # attn_norm / ffn_norm into its collapse, so the separate norms are
        # skipped for the seams it takes.
        self.fuse_seam_norm = HAS_AITER_MHC_FUSED_POST_PRE_DELAYED_RMS_NORM
        if HAS_AITER_MHC and not self.fuse_seam_norm:
            # The unfused delayed seam recovers the pre gate in a Triton kernel.
            MHC_PRE_MIX_KERNEL.register_warmup(
                hc_mult=self.hc_mult,
                hidden_size=self.hidden_size,
                max_num_tokens=vllm_config.scheduler_config.max_num_batched_tokens,
            )
        # Mega-MHC runs those seams in one launch from packed copies of the fn
        # weights. Its scratch is per stream and must exist before capture,
        # which DBO's ubatch streams do not guarantee.
        self.use_mega_mhc = (
            self.fuse_seam_norm
            and self.hc_mult == 4
            and not vllm_config.parallel_config.use_ubatching
            and bool(rocm_aiter_ops.is_mega_mhc_available())
        )
        self.hc_attn_fn_packed: torch.Tensor | None = None
        self.hc_ffn_fn_packed: torch.Tensor | None = None
        # Set at load: whether the attention / FFN seam also writes its layer
        # input as MXFP8 for the first GEMM (fused_wqa_wkv / shared gate_up).
        self.attn_seam_mxfp8 = False
        self.ffn_seam_mxfp8 = False
        # On gfx942, seams with a post block run as one AITER call
        # from MHC_SEAM_MIN_TOKENS tokens.
        self.mhc_seam = (
            partial(mhc_pre_delayed_seam, self.mhc_pre_delayed)
            if not self.fuse_seam_norm
            and supports_mhc_seam(self.hidden_size, self.hc_mult)
            else None
        )
        if self.mhc_seam is not None:
            logger.info_once(
                "mhc_seam: aiter mhc_fused_post_pre_delayed from %d tokens",
                MHC_SEAM_MIN_TOKENS,
            )
        # bound at load; None while all of them are off
        self.akr_mhc = akr_mhc.create(self, vllm_config)
        # Decode steps of an eligible layer may run as the mono decode layer.
        self.mono = MonoDecodeLayer.create(self, vllm_config)
        if self.mono is not None and self.mono.ffn_only:
            # A decode step hands wo_b's TP partial to the FFN launch; forward
            # reduces it on the others.
            self.attn.wo_b.reduce_results = False

    def process_weights_after_loading(self) -> None:
        if self.mono is not None:
            self.mono.build_runner(self.attn_norm.weight.device, self)
        if not self.use_mega_mhc or not self.hc_attn_fn.is_cuda:
            return
        # Reloads and in-place updates end here too; refilled in place, so
        # captured graphs read the new weights.
        for name in ("hc_attn_fn", "hc_ffn_fn"):
            refill_derived(
                self,
                f"{name}_packed",
                rocm_aiter_ops.mega_mhc_pack_fn(getattr(self, name)),
            )
        # Quantizing inside Mega-MHC is cheaper than a separate quant launch,
        # but only where the GEMM reads row-major MXFP8 as is. Sequence
        # parallel gathers the layer input first, which drops the copy.
        if not self.use_sequence_parallel:
            self.attn_seam_mxfp8 = takes_rocm_mxfp8_input(self.attn.fused_wqa_wkv)
            shared = self.ffn.shared_experts
            self.ffn_seam_mxfp8 = (
                self.ffn.use_mega_moe
                and shared is not None
                and takes_rocm_mxfp8_input(shared.gate_up_proj)
            )
        if self.mhc_overlap is not None:
            self.mhc_overlap.prepare_mega_mhc(self.hidden_size, self.hc_ffn_fn.device)

    @staticmethod
    def _hc_collapse(x: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
        """Hyper-connection collapse used by DSpark on ROCm."""
        return torch.ops.vllm.hc_collapse_triton(x, pre_mix)

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        input_ids: torch.Tensor | None,
        pre_mix: torch.Tensor | None = None,
        post_mix: torch.Tensor | None = None,
        res_mix: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
        engram_hashes: torch.Tensor | None = None,
        engram_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.mono is not None:
            out = self.mono(
                self,
                x,
                positions,
                residual,
                post_mix,
                res_mix,
                pre_mix,
                engram_hashes,
                engram_mask,
            )
            if out is not None:
                return out
        # Layer 0's attention seam keeps the separate attn_norm: where the fused
        # kernel exists (gfx950), that seam projects the 2-D embedding with the
        # folded hc_attn_fn_broadcast, which the fused kernel does not take.
        fuse_attn_norm = self.fuse_seam_norm and not (residual is None and x.dim() == 2)
        mhc_overlap = self.mhc_overlap
        if mhc_overlap is not None and (
            in_piecewise_cudagraph()
            or not 0 < positions.shape[0] <= MHC_OVERLAP_MAX_TOKENS
            or not torch.cuda.is_current_stream_capturing()
        ):
            # Fork only inside FULL graph capture, where the joins become graph
            # edges; HIP event waits at runtime are unreliable here.
            mhc_overlap = None
        num_tokens = positions.shape[0]
        akr = self.akr_mhc
        if akr is not None and akr.seam_ok(num_tokens):
            # The amd_kernels seam keeps one scratch per device: serial only.
            mhc_overlap = None
        mhc_pre = (
            partial(mhc_pre_delayed_overlap, self.mhc_pre_delayed, overlap=mhc_overlap)
            if mhc_overlap is not None
            else self.mhc_seam or self.mhc_pre_delayed
        )
        # The overlap's layer input comes from the Triton collapse, not Mega-MHC.
        mxfp8_pre = partial(mhc_pre_delayed_mxfp8, self.mhc_pre_delayed)
        attn_pre_fn = (
            mxfp8_pre if mhc_overlap is None and self.attn_seam_mxfp8 else mhc_pre
        )
        ffn_pre_fn = (
            mxfp8_pre if mhc_overlap is None and self.ffn_seam_mxfp8 else mhc_pre
        )
        step = akr.begin_step() if akr is not None else None
        carried = isinstance(x, akr_mhc.SeamCarry)
        carried_codes = None
        aux_inputs = None
        if akr is not None and step is not None:
            # amd_kernels route `mhc_seam` (norm.mhc_post_pre_rmsnorm) in place
            # of the seams below, falling back to them per call
            mhc_pre = partial(akr.pre, mhc_pre)
            attn_pre_fn = partial(akr.pre, attn_pre_fn)
            ffn_pre_fn = partial(akr.pre, ffn_pre_fn)
            if step.want_aux and residual is not None and not carried:
                aux_inputs = (x, residual, post_mix, res_mix)
            akr.want_aux = aux_inputs is not None
            # The seam writes the layer input as MXFP8 too where the stock
            # fused wq_a + wkv reads it.
            akr.want_quant = not carried and akr.attn_wants_codes(num_tokens)
        # The reference collapses each sublayer's input with the *previous*
        # sublayer's pre-mix: attention uses the pre-mix carried in (identity
        # for the first layer), the FFN uses this layer's attention pre-mix.
        if carried:
            # The previous layer's FFN epilogue chain ran this attention seam.
            assert fuse_attn_norm and residual is not None
            attn_pre, x, carried_codes = x.attn_pre, x.layer_input, x.codes
        elif residual is None:
            if x.dim() == 2:
                # First layer: the stream is the embedding broadcast to hc
                # copies and the identity pre-mix selects copy 0.
                residual = x.unsqueeze(1).expand(-1, self.hc_mult, -1).contiguous()
                # gfx942 projects the expanded residual with the unfolded hc_attn_fn,
                # which AITER takes; the equal hc copies only reorder the additions.
                unfolded = on_gfx942()
                if not unfolded:
                    assert self.hc_attn_fn_broadcast is not None
                residual, post_mix, res_mix, x, attn_pre = mhc_pre(
                    residual,
                    self.hc_attn_fn if unfolded else self.hc_attn_fn_broadcast,
                    self.hc_attn_scale,
                    self.hc_attn_base,
                    self.rms_norm_eps,
                    self.hc_eps,
                    self.hc_eps,
                    self.hc_post_alpha,
                    self.hc_sinkhorn_iters,
                    x=None if unfolded else x,
                )
            else:
                residual = x
                residual, post_mix, res_mix, x, attn_pre = attn_pre_fn(
                    residual,
                    self.hc_attn_fn,
                    self.hc_attn_scale,
                    self.hc_attn_base,
                    self.rms_norm_eps,
                    self.hc_eps,
                    self.hc_eps,
                    self.hc_post_alpha,
                    self.hc_sinkhorn_iters,
                    pre_mix=pre_mix,
                    norm_weight=self.attn_norm.weight if self.fuse_seam_norm else None,
                    norm_eps=self.attn_norm.variance_epsilon,
                    fn_packed=self.hc_attn_fn_packed,
                )
        else:
            pre_args = (
                self.hc_attn_fn,
                self.hc_attn_scale,
                self.hc_attn_base,
                self.rms_norm_eps,
                self.hc_eps,
                self.hc_eps,
                self.hc_post_alpha,
                self.hc_sinkhorn_iters,
            )
            if self.engram is not None and engram_hashes is not None:
                # Engram injection happens between the previous sublayer's
                # post and this block's pre, on the full hc stream, so the
                # mix coefficients see the injected stream. That read of the
                # residual is what stops the post from fusing into the pre
                # here, unlike the attention seam below.
                residual = self.mhc_post(x, residual, post_mix, res_mix)
                residual = self.engram(
                    residual,
                    engram_hashes[:, self.engram.layer_hash_index],
                    engram_mask,
                )
                residual, post_mix, res_mix, x, attn_pre = attn_pre_fn(
                    residual,
                    *pre_args,
                    pre_mix=pre_mix,
                    norm_weight=self.attn_norm.weight if self.fuse_seam_norm else None,
                    norm_eps=self.attn_norm.variance_epsilon,
                    fn_packed=self.hc_attn_fn_packed,
                )
            else:
                (
                    residual,
                    post_mix,
                    res_mix,
                    x,
                    attn_pre,
                ) = attn_pre_fn(
                    residual,
                    *pre_args,
                    pre_mix=pre_mix,
                    sublayer_out=x,
                    post_layer_mix=post_mix,
                    comb_res_mix=res_mix,
                    norm_weight=self.attn_norm.weight if self.fuse_seam_norm else None,
                    norm_eps=self.attn_norm.variance_epsilon,
                    fn_packed=self.hc_attn_fn_packed,
                )
        if not fuse_attn_norm:
            x = self.attn_norm(x)
        if akr is not None:
            akr_mhc.attach_codes(
                x, carried_codes if carried else akr.quant_output(x.dtype)
            )
        if akr is not None and aux_inputs is not None:
            # DSpark auxiliary hidden state of the previous layer: the mean of
            # the streams this seam's post-mix formed.
            akr.aux_out = (
                akr.last_aux
                if akr.last_aux is not None
                else self.mhc_post(*aux_inputs).mean(dim=1)
            )

        if self.use_sequence_parallel:
            x = sp_all_gather(x)[: positions.shape[0]]

        # amd_kernels route `mhc_wo_b` (gemm.mxfp8_postmix_gates_gemm,
        # norm.mhc_gate_finish): wo_b with the attention post-mix as its
        # epilogue, then the FFN seam. forward_codes does nothing and returns
        # None where wo_a does not serve.
        wo_a_out = None
        ffn_quant = None
        if akr is not None and akr.wo_b_chain_ok(num_tokens):
            wo_a_out = self.attn.forward_codes(positions, x, None)
        if akr is not None and wo_a_out is not None:
            residual, post_mix, res_mix, x, ffn_pre, ffn_quant = akr.wo_b_chain(
                wo_a_out,
                residual,
                post_mix,
                res_mix,
                attn_pre,
                quant=akr_moe.wants_x_quant(self.ffn, num_tokens),
                dtype=x.dtype,
            )
            akr_mhc.attach_codes(x, ffn_quant)
        else:
            x = self.attn(positions, x, None)
        if mhc_overlap is not None:
            mhc_overlap.join()
        if wo_a_out is not None:
            pass
        elif self.use_sequence_parallel:
            x = sp_reduce_scatter(x)
        elif self.mono is not None and self.mono.ffn_only:
            out = self.mono.ffn(self, x, residual, post_mix, res_mix, attn_pre)
            if out is not None:
                return out
            x = tensor_model_parallel_all_reduce(x)

        if wo_a_out is None:
            if akr is not None:
                akr.want_quant = akr_moe.wants_x_quant(self.ffn, num_tokens)
            residual, post_mix, res_mix, x, ffn_pre = ffn_pre_fn(
                residual,
                self.hc_ffn_fn,
                self.hc_ffn_scale,
                self.hc_ffn_base,
                self.rms_norm_eps,
                self.hc_eps,
                self.hc_eps,
                self.hc_post_alpha,
                self.hc_sinkhorn_iters,
                pre_mix=attn_pre,
                sublayer_out=x,
                post_layer_mix=post_mix,
                comb_res_mix=res_mix,
                norm_weight=self.ffn_norm.weight if self.fuse_seam_norm else None,
                norm_eps=self.ffn_norm.variance_epsilon,
                fn_packed=self.hc_ffn_fn_packed,
            )
            if not self.fuse_seam_norm:
                x = self.ffn_norm(x)
            if akr is not None:
                ffn_quant = akr.quant_output(x.dtype)
                if ffn_quant is None:
                    # AITER's MXFP8 seam ran: its copy feeds the routes too
                    ffn_quant = akr_mhc.attached_codes(x)
                else:
                    akr_mhc.attach_codes(x, ffn_quant)
        # amd_kernels route `mhc_ffn` (gemm.mxfp8_postmix_gates_gemm,
        # norm.mhc_gate_finish): shared-expert down + routed add + FFN post-mix
        # as one GEMM epilogue, then the next layer's attention seam.
        # forward_parts does nothing and returns None where the shared-expert
        # route does not serve; every rank still makes exactly one
        # routed-experts call per layer.
        if (
            akr is not None
            and step is not None
            and akr.ffn_chain_ok(num_tokens, step.next_layer)
        ):
            parts = akr_moe.forward_parts(self.ffn, x, input_ids, ffn_quant)
            if parts is not None:
                routed, shared_act = parts
                residual, post_mix, res_mix, carry = akr.ffn_chain(
                    step.next_layer,
                    shared_act,
                    routed,
                    residual,
                    post_mix,
                    res_mix,
                    ffn_pre,
                    aux=step.chain_aux,
                )
                return carry, residual, post_mix, res_mix, ffn_pre
        if ffn_quant is None:
            x = self.ffn(x, input_ids)
        else:
            x = self.ffn(x, input_ids, x_quant=ffn_quant)
        if mhc_overlap is not None:
            mhc_overlap.join()
        return x, residual, post_mix, res_mix, ffn_pre

    def write_kv(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        input_ids: torch.Tensor | None,
        pre_mix: torch.Tensor,
        post_mix: torch.Tensor,
        res_mix: torch.Tensor,
        residual: torch.Tensor,
    ) -> None:
        """Write the KV `forward` would for the replay layers' inputs, skipping
        the rest of the layer; the replay batch then reruns its rows."""
        # The replay batch rules out Engram and sequence parallel here.
        assert self.engram is None and not self.use_sequence_parallel
        fuse_attn_norm = self.fuse_seam_norm
        pre_fn = (
            partial(mhc_pre_delayed_mxfp8, self.mhc_pre_delayed)
            if self.attn_seam_mxfp8
            else self.mhc_seam or self.mhc_pre_delayed
        )
        residual, post_mix, res_mix, x, _attn_pre = pre_fn(
            residual,
            self.hc_attn_fn,
            self.hc_attn_scale,
            self.hc_attn_base,
            self.rms_norm_eps,
            self.hc_eps,
            self.hc_eps,
            self.hc_post_alpha,
            self.hc_sinkhorn_iters,
            pre_mix=pre_mix,
            sublayer_out=x,
            post_layer_mix=post_mix,
            comb_res_mix=res_mix,
            norm_weight=self.attn_norm.weight if fuse_attn_norm else None,
            norm_eps=self.attn_norm.variance_epsilon,
            fn_packed=self.hc_attn_fn_packed,
        )
        if not fuse_attn_norm:
            x = self.attn_norm(x)
        self.attn.forward_kv(positions, x)


class DeepseekV4Model(nn.Module, EagleModelMixin):
    _mono_link_key: tuple[int, ...] | None = None
    # amd_kernels mHC tail (set at load) and its per-step aux request
    akr_tail_ready = False
    akr_tail_aux = False

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()

        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.quant_config = quant_config
        self.parallel_config = vllm_config.parallel_config
        _validate_pcp_config(vllm_config)
        self.use_mega_moe = vllm_config.kernel_config.moe_backend == "aiter_mega_moe"
        self.use_sequence_parallel = _use_sequence_parallel(vllm_config)
        if self.use_mega_moe and not vllm_config.parallel_config.enable_expert_parallel:
            raise NotImplementedError(
                "DeepSeek V4 MegaMoE currently requires expert parallel. "
                "Enable it with --enable-expert-parallel, or pick a different "
                "moe backend."
            )
        self.vocab_size = config.vocab_size
        self.hc_eps = config.hc_eps
        self.hc_mult = config.hc_mult
        self.hc_dim = self.hc_mult * config.hidden_size
        self.rms_norm_eps = config.rms_norm_eps

        # Three aux streams: one per non-default input GEMM in
        # DeepseekV4Attention._run_parallel_input_projections
        # (compressor kv_score, indexer.weights_proj). fused_wqa_wkv stays on
        # the default stream.
        aux_stream_list = [torch.cuda.Stream() for _ in range(3)]
        mhc_overlap = MHCOverlapStream() if supports_mhc_overlap(vllm_config) else None

        # Reserved topk indices buffer for all Indexer layers to reuse.
        self.topk_indices_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            config.index_topk,
            dtype=torch.int32,
        )

        # Two-level candidate filtering: the indexer at
        # candidate_source_layer_id publishes the top candidate blocks of
        # compressed positions here; later ratio-1 indexers (24/28/32/36)
        # mask their scores with it.
        candidate_source_layer = getattr(config, "candidate_source_layer_id", -1)
        candidate_topk_blocks = getattr(config, "candidate_topk_blocks", 0)
        if candidate_source_layer >= 0 and candidate_topk_blocks > 0:
            self.candidate_block_buffer = torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                candidate_topk_blocks,
                dtype=torch.int32,
            )
        else:
            self.candidate_block_buffer = None

        if get_pp_group().is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                prefix=f"{prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = PPMissingLayer()

        self.engram_layout = EngramLayout.from_config(config)
        self.engram_dp_shared_memory = False
        if self.engram_layout is not None:
            engram_config = vllm_config.engram_config
            if engram_config is not None and engram_config.dp_shared_memory:
                engram_config.dp_shared_memory = can_share_engram_tables(
                    self.engram_layout
                )
                self.engram_dp_shared_memory = engram_config.dp_shared_memory

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: DeepseekV4DecoderLayer(
                vllm_config,
                prefix=prefix,
                topk_indices_buffer=self.topk_indices_buffer,
                aux_stream_list=aux_stream_list,
                candidate_block_buffer=self.candidate_block_buffer,
                engram_layout=self.engram_layout,
                mhc_overlap=mhc_overlap,
            ),
            prefix=f"{prefix}.layers",
        )
        engram = next(
            (
                layer.engram
                for layer in islice(self.layers, self.start_layer, self.end_layer)
                if getattr(layer, "engram", None) is not None
            ),
            None,
        )
        if engram is not None:
            # Shared host tables and GPU peer reads look up only local tokens.
            self.engram_dp_shared_memory = engram.embed_tokens.dp_size == 1

        # Config flag is the switch. On ROCm, attention forces
        # swa_cache_layer.bounded_replay off unless the CDNA version
        # is compatible.
        self.decoder_replay_layers: DecoderReplayLayers | None = None
        self.decoder_replay_start = self.end_layer
        cut = max(config.kv_source_layer_ids)
        if (
            vllm_config.cache_config.swa_bounded_replay
            and cut < self.end_layer - 1
            and self._decoder_replay_supported(vllm_config, cut)
        ):
            assert self.layers[cut].attn.compress_ratio <= 1
            # The last KV source writes every row's KV, then replays.
            self.decoder_replay_start = cut
            # The attention metadata keys the replay layers read.
            metadata_prefixes: set[str] = set()
            for layer in islice(self.layers, cut, self.end_layer):
                attn = typing.cast(DeepseekV4DecoderLayer, layer).attn
                metadata_prefixes.add(attn.swa_cache_layer.prefix)
                if attn.compressed_cache_prefix is not None:
                    metadata_prefixes.add(attn.compressed_cache_prefix)
                if attn.indexer is not None:
                    metadata_prefixes.add(attn.indexer.k_cache.prefix)
            self.decoder_replay_layers = DecoderReplayLayers(
                config.sliding_window,
                self._run_replay_layers,
                self.layers[cut].write_kv,
                metadata_prefixes,
                self.layers[cut].attn.swa_cache_layer.prefix,
                lambda: any(i < cut for i in self.aux_hidden_state_layers),
                finalize=self._finalize_replay_rows,
            )
            logger.info_once(
                "Decoder SWA bounded replay: in eager prefill steps, layer %d "
                "writes its KV for every token, and the rest of it and layers "
                "%d-%d run on each request's last %d tokens only.",
                cut,
                cut + 1,
                self.end_layer - 1,
                config.sliding_window,
            )

        # The n-gram hash needs a slot-keyed rolling store of compressed ids
        # (chunked prefill / decode lookback); key it off the first local
        # layer's sliding-window KV cache. Only PP ranks owning an engram
        # layer need it.
        self.engram_hash: NgramHashState | None = None
        self.engram_swa_prefix: str | None = None
        if self.engram_layout is not None:
            local_engram = any(
                isinstance(layer, DeepseekV4DecoderLayer) and layer.engram is not None
                for layer in islice(self.layers, self.start_layer, self.end_layer)
            )
            if local_engram:
                first_layer = next(
                    iter(islice(self.layers, self.start_layer, self.end_layer))
                )
                swa_cache_module = first_layer.attn.swa_cache_layer
                self.engram_hash = NgramHashState(
                    vllm_config, self.engram_layout, swa_cache_module
                )
                self.engram_swa_prefix = swa_cache_module.prefix

        if get_pp_group().is_last_rank:
            self.norm = RMSNorm(config.hidden_size, self.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()

        self.mhc_post = MHCPostOp()

        spec_config = vllm_config.speculative_config
        if get_pp_group().is_last_rank and needs_mtp_hidden_buffer(spec_config):
            self._mtp_hidden_buffer = torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                self.hc_dim,
                dtype=vllm_config.model_config.dtype,
            )
        else:
            self._mtp_hidden_buffer = None

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        if glue.step_glue_on():
            fused = glue.fused_embedding(self.embed_tokens, input_ids)
            if fused is not None:
                return fused
        return self.embed_tokens(input_ids)

    def _link_mono(self) -> None:
        key = tuple(self.aux_hidden_state_layers)
        if key != self._mono_link_key:
            self._mono_link_key = key
            link_layers(
                list(islice(self.layers, self.start_layer, self.end_layer)), key
            )

    def make_empty_intermediate_tensors(
        self,
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> IntermediateTensors:
        # PP intermediate tensors carry the multi-stream hidden_states
        # of shape (num_tokens, hc_mult, hidden_size) — V4 expands the
        # token embedding to hc_mult streams before the first decoder
        # layer and keeps that shape until the final hc collapse — plus the
        # (num_tokens, hc_mult) pre-mix the next rank's first layer needs
        # for its attention collapse.
        return IntermediateTensors(
            {
                "hidden_states": torch.zeros(
                    (batch_size, self.hc_mult, self.config.hidden_size),
                    dtype=dtype,
                    device=device,
                ),
                "pre_mix": torch.zeros(
                    (batch_size, self.hc_mult),
                    dtype=torch.float32,
                    device=device,
                ),
            }
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
        lookback_token_ids: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_input_ids(input_ids)
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]

        # Engram n-gram hashes for the whole (flattened) batch, computed once
        # on the full token stream — before any sequence-parallel sharding —
        # and consumed by the engram layers (1 and 14) below. Profile runs
        # (KV cache unbound) look up dead rows instead.
        engram_hashes: torch.Tensor | None = None
        engram_mask: torch.Tensor | None = None
        if (
            self.engram_hash is not None
            and input_ids is not None
            and is_forward_context_available()
        ):
            attn_metadata = get_forward_context().attn_metadata
            if isinstance(attn_metadata, list):
                attn_metadata = attn_metadata[dbo_current_ubatch_id()]
            if isinstance(attn_metadata, dict) and self.engram_hash.ensure_cache():
                assert self.engram_swa_prefix is not None
                swa_metadata = typing.cast(
                    "DeepseekSparseSWAMetadata", attn_metadata[self.engram_swa_prefix]
                )
                # Image-span tokens are dead: they break n-grams (hash op
                # takes True=dead) and their gate is zeroed (Engram.forward
                # takes True=keep).
                if lookback_token_ids is None:
                    raise NotImplementedError(
                        "engram needs `lookback_token_ids` from the model runner"
                    )
                if (
                    glue.step_glue_on()
                    and input_ids.ndim == 1
                    and input_ids.is_contiguous()
                ):
                    image_mask, engram_mask, lookback_dead = glue.engram_masks(
                        input_ids, lookback_token_ids, IMAGE_SENTINEL_BASE_ID
                    )
                else:
                    image_mask = image_sentinel_mask(input_ids)
                    engram_mask = ~image_mask
                    lookback_dead = image_sentinel_mask(lookback_token_ids)
                engram_hashes = self.engram_hash(
                    input_ids,
                    positions,
                    swa_metadata.query_start_loc,
                    image_mask,
                    lookback_token_ids,
                    lookback_dead,
                )
            else:
                # DP-sharded lookups are collective, so a replica skipping the
                # hash still has to reach them; the memory profile also has to
                # see the Engram activations.
                engram_hashes, engram_mask = self.engram_hash.dummy_hashes(input_ids)
            if engram_hashes is not None:
                # Gather all Engram rows before entering the decoder layers.
                # One gather feeds every layer sharing the DP-split table.
                gathered_hashes = gather_engram_hashes(
                    engram_hashes, dp_shared_memory=self.engram_dp_shared_memory
                )
                for layer in islice(self.layers, self.start_layer, self.end_layer):
                    engram = getattr(layer, "engram", None)
                    if engram is not None:
                        engram.prepare_embeddings(
                            gathered_hashes[:, engram.layer_hash_index]
                        )

        full_num_tokens = positions.shape[0]
        if self.use_sequence_parallel:
            if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
                forward_context = get_forward_context()
                forward_context.is_padding = sp_padding_mask(
                    forward_context.is_padding, hidden_states
                )
            hidden_states = sp_shard(hidden_states)
            input_ids = sp_shard(input_ids)

        if (
            input_ids is not None
            and self.parallel_config.prefill_context_parallel_size > 1
            and not self.parallel_config.enable_expert_parallel
        ):
            input_ids = get_pcp_group().all_gather(input_ids, dim=0)

        residual, post_mix, res_mix = None, None, None
        pre_mix: torch.Tensor | None = None
        if not get_pp_group().is_first_rank:
            assert intermediate_tensors is not None
            pre_mix = intermediate_tensors["pre_mix"]
        self._link_mono()
        # The aux layers' hc means run as one launch after the layers.
        defer_aux_mean = (
            glue.step_glue_on()
            and self.decoder_replay_layers is None
            and not self.use_sequence_parallel
        )
        (
            hidden_states,
            residual,
            post_mix,
            res_mix,
            pre_mix,
            aux_hidden_states,
            final_aux_recon,
            ran_layers,
        ) = self._run_layers(
            range(self.start_layer, self.decoder_replay_start),
            hidden_states,
            positions,
            input_ids,
            pre_mix,
            post_mix,
            res_mix,
            residual,
            engram_hashes,
            engram_mask,
            full_num_tokens,
            defer_aux_mean=defer_aux_mean,
        )
        if defer_aux_mean:
            aux_hidden_states = glue.mean_hc(aux_hidden_states)
        # Replay collapses inside its own batch. The early loop still sets
        # ran_layers, so that flag alone must not post again on the full batch.
        collapsed = False
        if self.decoder_replay_layers is not None:
            if self.decoder_replay_layers.uses_replay_batch():
                mono_flush()
            hidden_states, pre_mix, *late_aux = self.decoder_replay_layers(
                hidden_states,
                positions,
                input_ids,
                pre_mix,
                post_mix,
                res_mix,
                residual,
            )
            aux_hidden_states.extend(late_aux)
            final_aux_recon = None
            collapsed = True
        mono_flush()
        if (
            ran_layers
            and not collapsed
            and get_pp_group().is_last_rank
            and akr_mhc.tail_ok(self, hidden_states.shape[0])
        ):
            # amd_kernels route `mhc_tail` (norm.mhc_post_collapse_rmsnorm)
            assert pre_mix is not None
            return akr_mhc.model_tail(
                self,
                hidden_states,
                residual,
                post_mix,
                res_mix,
                pre_mix,
                aux_hidden_states,
                final_aux_recon,
            )
        if ran_layers and not collapsed:
            if (
                self.end_layer in self.aux_hidden_state_layers
                and final_aux_recon is not None
            ):
                hidden_states = final_aux_recon
            else:
                hidden_states = self.mhc_post(
                    hidden_states, residual, post_mix, res_mix
                )

        if not get_pp_group().is_last_rank:
            return IntermediateTensors(
                {"hidden_states": hidden_states, "pre_mix": pre_mix}
            )

        if self.use_sequence_parallel:
            hidden_states = sp_all_gather(hidden_states)[:full_num_tokens]
            pre_mix = sp_all_gather(pre_mix)[:full_num_tokens]

        if self._mtp_hidden_buffer is not None:
            num_tokens = hidden_states.shape[0]
            self._mtp_hidden_buffer[:num_tokens].copy_(hidden_states.flatten(1))

        if pre_mix is None:
            # The replay batch collapsed and normed its rows already
            # (`_finalize_replay_rows`); the trimmed rows are not computed.
            if len(aux_hidden_states) > 0:
                return hidden_states, aux_hidden_states
            return hidden_states

        # Collapse the hc copies with the pre-mix from the last layer's FFN
        # mixes — the mix the reference applies via
        # ``last_layer.hc_pre(h, pre_mix)`` (v4.1 has no learned hc_head).
        assert pre_mix is not None
        hidden_states = torch.ops.vllm.hc_collapse_triton(hidden_states, pre_mix)
        hidden_states = self.norm(hidden_states)
        if len(aux_hidden_states) > 0:
            return hidden_states, aux_hidden_states
        return hidden_states

    def _run_layers(
        self,
        layer_ids: range,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        input_ids: torch.Tensor | None,
        pre_mix: torch.Tensor | None,
        post_mix: torch.Tensor | None,
        res_mix: torch.Tensor | None,
        residual: torch.Tensor | None,
        engram_hashes: torch.Tensor | None,
        engram_mask: torch.Tensor | None,
        full_num_tokens: int,
        defer_aux_mean: bool = False,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        list[torch.Tensor],
        torch.Tensor | None,
        bool,
    ]:
        aux_hidden_states: list[torch.Tensor] = []
        final_aux_recon: torch.Tensor | None = None
        ran_layers = False
        self.akr_tail_aux = False
        akr_aux_layers: set[int] = set()
        for idx in layer_ids:
            ran_layers = True
            layer = self.layers[idx]
            mhc = getattr(layer, "akr_mhc", None)
            if mhc is not None:
                nxt = idx + 1
                mhc.plan_step(
                    want_aux=idx in akr_aux_layers,
                    next_layer=(
                        self.layers[nxt]
                        if nxt in layer_ids and nxt < self.end_layer
                        else None
                    ),
                    chain_aux=nxt in self.aux_hidden_state_layers,
                )
            hidden_states, residual, post_mix, res_mix, pre_mix = layer(
                hidden_states,
                positions,
                input_ids,
                pre_mix,
                post_mix,
                res_mix,
                residual,
                engram_hashes,
                engram_mask,
            )
            if idx in akr_aux_layers:
                aux_hidden_states.append(layer.akr_mhc.aux_out)
            if isinstance(hidden_states, akr_mhc.SeamCarry):
                # residual is already the post-mixed stream
                if idx + 1 in self.aux_hidden_state_layers:
                    aux_hidden_states.append(
                        hidden_states.aux
                        if hidden_states.aux is not None
                        else residual.mean(dim=1)
                    )
                    final_aux_recon = None
                continue
            if idx + 1 in self.aux_hidden_state_layers and akr_mhc.defer_aux(
                self, idx + 1, layer_ids, hidden_states.shape[0]
            ):
                # The next seam (or the model tail) emits the stream mean.
                if idx + 1 == self.end_layer:
                    self.akr_tail_aux = True
                else:
                    akr_aux_layers.add(idx + 1)
                final_aux_recon = None
                continue
            # The aux id of the first replay layer is the post of the last
            # full-batch layer. Capture it on the trimmed rows instead.
            if idx + 1 in self.aux_hidden_state_layers and not (
                self.decoder_replay_layers is not None
                and idx + 1 == self.decoder_replay_start
            ):
                mono_flush()
                aux_recon = self.mhc_post(hidden_states, residual, post_mix, res_mix)
                # Deferred: the caller means every aux stream in one launch.
                aux_hidden_state = (
                    aux_recon if defer_aux_mean else aux_recon.mean(dim=1)
                )
                if self.use_sequence_parallel:
                    aux_hidden_state = sp_all_gather(aux_hidden_state)[:full_num_tokens]
                aux_hidden_states.append(aux_hidden_state)
                final_aux_recon = aux_recon
        return (
            hidden_states,
            residual,
            post_mix,
            res_mix,
            pre_mix,
            aux_hidden_states,
            final_aux_recon,
            ran_layers,
        )

    def _run_replay_layers(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        input_ids: torch.Tensor | None,
        pre_mix: torch.Tensor,
        post_mix: torch.Tensor,
        res_mix: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """Layers past the last KV source, on the rows they are given.

        The final `mhc_post` runs here, on this batch. The return is
        `(hidden_states, pre_mix, *aux)`.
        """
        # Post of the layer before the cut. These rows are already trimmed,
        # and sequence parallel is unsupported while replay is on.
        # The aux layers' hc means run as one launch (glue.mean_hc).
        defer_aux_mean = glue.step_glue_on()
        cut_aux: list[torch.Tensor] = []
        if self.decoder_replay_start in self.aux_hidden_state_layers:
            mono_flush()
            cut_recon = self.mhc_post(hidden_states, residual, post_mix, res_mix)
            cut_aux.append(cut_recon if defer_aux_mean else cut_recon.mean(dim=1))
        (
            hidden_states,
            residual,
            post_mix,
            res_mix,
            pre_mix,
            aux,
            final_aux_recon,
            ran_layers,
        ) = self._run_layers(
            range(self.decoder_replay_start, self.end_layer),
            hidden_states,
            positions,
            input_ids,
            pre_mix,
            post_mix,
            res_mix,
            residual,
            None,
            None,
            positions.shape[0],
            defer_aux_mean=defer_aux_mean,
        )
        if defer_aux_mean:
            means = glue.mean_hc(cut_aux + aux)
            cut_aux, aux = means[: len(cut_aux)], means[len(cut_aux) :]
        mono_flush()
        assert residual is not None and post_mix is not None
        assert res_mix is not None and pre_mix is not None
        if (
            self.end_layer in self.aux_hidden_state_layers
            and final_aux_recon is not None
        ):
            hidden_states = final_aux_recon
        elif ran_layers:
            hidden_states = self.mhc_post(hidden_states, residual, post_mix, res_mix)
        return (hidden_states, pre_mix, *cut_aux, *aux)

    def _finalize_replay_rows(
        self, hidden_states: torch.Tensor, pre_mix: torch.Tensor
    ) -> torch.Tensor | None:
        """`DecoderReplayLayers.finalize`: `forward`'s final hc collapse and norm
        on the replay rows only, unless the pre-collapse hidden states of every
        row are needed (the MTP hidden buffer)."""
        if self._mtp_hidden_buffer is not None or not get_pp_group().is_last_rank:
            return None
        hidden_states = torch.ops.vllm.hc_collapse_triton(hidden_states, pre_mix)
        return self.norm(hidden_states)

    def _decoder_replay_supported(self, vllm_config: VllmConfig, cut: int) -> bool:
        """Whether this rank may replay from layer `cut` on; warns when not."""
        parallel_config = vllm_config.parallel_config
        spec_config = vllm_config.speculative_config
        draft_config = spec_config.draft_model_config if spec_config else None
        draft_hf_config = getattr(draft_config, "hf_config", None)
        draft_window = getattr(draft_hf_config, "sliding_window", None)
        draft_layer_types = getattr(draft_hf_config, "layer_types", None) or ()
        window = self.config.sliding_window
        if self.start_layer > cut or self.end_layer < self.config.num_hidden_layers:
            reason = (
                "the pipeline stage holding the last KV source layer must also "
                "hold every layer after it"
            )
        elif (
            self.use_sequence_parallel
            or parallel_config.prefill_context_parallel_size > 1
            or parallel_config.use_ubatching
        ):
            reason = (
                "the replay-layer batch shrinks per rank, which sequence and "
                "prefill-context parallelism and microbatching cannot follow"
            )
        elif any(i >= cut for i in getattr(self.config, "engram_layer_ids", ())):
            reason = "an Engram layer sits at or after the last KV source layer"
        elif draft_config is not None and (
            draft_window is None
            or draft_window > window
            or any(t != "sliding_attention" for t in draft_layer_types)
        ):
            reason = (
                f"the drafter (sliding window {draft_window}) reads hidden states "
                f"outside the target's {window}-token window"
            )
        else:
            return True
        logger.warning_once("Decoder SWA bounded replay is off: %s.", reason)
        return False

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            ("gate_up_proj", "w1", 0),
            ("gate_up_proj", "w3", 1),
            ("attn.fused_wqa_wkv", "attn.wq_a", 0),
            ("attn.fused_wqa_wkv", "attn.wkv", 1),
            ("compressor.fused_wkv_wgate", "compressor.wkv", 0),
            ("compressor.fused_wkv_wgate", "compressor.wgate", 1),
        ]
        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()

        def _resolve_param_name(name: str) -> str:
            """Resolve scale naming across ROCm FP8 and MXFP8 methods."""
            if name.endswith("_inv"):
                direct_name = name.removesuffix("_inv")
                if direct_name in params_dict:
                    return direct_name
            inv_name = f"{name}_inv"
            if name not in params_dict and inv_name in params_dict:
                return inv_name
            return name

        # Pre-compute expert mapping ONCE.
        expert_mapping = self.get_expert_mapping()

        # Block-FP8 shared experts: pad the intermediate up to the TP-uniform
        # block count so the standard loaders below slice it evenly (trailing
        # ranks land on the zero pad). SP / unquantized ones need no padding.
        pad_shared_expert = (
            getattr(self.quant_config, "weight_block_size", None) is not None
            and not self.use_sequence_parallel
        )

        for name, loaded_weight in weights:
            if name.startswith(("vision.", "aligner.", "image_")):
                # Vision weights are loaded by the outer multimodal wrapper.
                logger.warning_once("Skipping non-text weight: %s", name)
                continue
            if pad_shared_expert and ".shared_experts." in name:
                loaded_weight = self._pad_shared_expert_weight(
                    self.quant_config, name, loaded_weight
                )
            for param_name, weight_name, shard_id in stacked_params_mapping:
                # Skip non-stacked layers and experts (experts handled below).
                if ".experts." in name:
                    continue
                if weight_name not in name:
                    continue
                name = name.replace(weight_name, param_name)

                if is_pp_missing_parameter(name, self):
                    break
                name = _resolve_param_name(name)
                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                loaded_params.add(name)
                break
            else:
                if ".experts." in name:
                    # E8M0 scales are stored as float8_e8m0fnu in
                    # checkpoints but the MoE param is uint8. copy_()
                    # would do a numeric conversion (e.g. 2^-7 → 0),
                    # destroying the raw exponent bytes.
                    if (
                        "weight_scale" in name
                        and loaded_weight.dtype == torch.float8_e8m0fnu
                    ):
                        loaded_weight = loaded_weight.view(torch.uint8)
                    for mapping in expert_mapping:
                        param_name, weight_name, expert_id, expert_shard_id = mapping
                        if weight_name not in name:
                            continue
                        name_mapped = name.replace(weight_name, param_name)
                        if is_pp_missing_parameter(name_mapped, self):
                            continue
                        name_mapped = _resolve_param_name(name_mapped)
                        param = params_dict[name_mapped]
                        # We should ask the weight loader to return success or not
                        # here since otherwise we may skip experts with other
                        # available replicas.
                        weight_loader = typing.cast(
                            Callable[..., bool], param.weight_loader
                        )
                        success = weight_loader(
                            param,
                            loaded_weight,
                            name_mapped,
                            shard_id=expert_shard_id,
                            expert_id=expert_id,
                            return_success=True,
                        )
                        if success:
                            loaded_params.add(name_mapped)
                            break
                    continue
                else:
                    if is_pp_missing_parameter(name, self):
                        continue
                    name = _resolve_param_name(name)
                    param = params_dict[name]
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight)
                    loaded_params.add(name)
                    continue

        return loaded_params

    @staticmethod
    def _pad_shared_expert_weight(
        quant_config: QuantizationConfig | None,
        name: str,
        loaded_weight: torch.Tensor,
    ) -> torch.Tensor:
        """Zero-pad a block-FP8 shared-expert weight/scale on its intermediate
        axis so the standard TP loaders split it into even, block-aligned shards
        (trailing ranks get the zero pad). gate (w1)/up (w3) [I, H] pad dim 0;
        down (w2 -> down_proj) [H, I] pads dim 1.
        """
        block_size = getattr(quant_config, "weight_block_size", None)
        assert block_size is not None
        # Round the intermediate axis up to a whole number of TP shards. The axis
        # is in elements for weights (step = block) and in blocks for scales.
        step = (
            1 if name.endswith(("weight_scale_inv", "weight_scale")) else block_size[0]
        )
        dim = 1 if ".down_proj." in name else 0
        mult = get_tensor_model_parallel_world_size() * step
        pad = cdiv(loaded_weight.shape[dim], mult) * mult - loaded_weight.shape[dim]
        if pad == 0:
            return loaded_weight
        pad_shape = list(loaded_weight.shape)
        pad_shape[dim] = pad
        return torch.cat([loaded_weight, loaded_weight.new_zeros(pad_shape)], dim=dim)

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        # Params for weights, fp8 weight scales, fp8 activation scales
        # (param_name, weight_name, expert_id, shard_id)
        return fused_moe_make_expert_params_mapping(
            self,
            ckpt_gate_proj_name="w1",
            ckpt_down_proj_name="w2",
            ckpt_up_proj_name="w3",
            num_experts=self.config.n_routed_experts,
            routed_experts_prefix="" if self.use_mega_moe else "routed_experts",
        )

    def finalize_mega_moe_weights(self) -> None:
        if self.use_mega_moe:
            finalize_mega_moe_weights(self)

    def finalize_mhc_broadcast_weights(self) -> None:
        if not get_pp_group().is_first_rank or self.start_layer >= self.end_layer:
            return
        layer = self.layers[self.start_layer]
        if isinstance(layer, DeepseekV4DecoderLayer):
            broadcast = (
                layer.hc_attn_fn.detach()
                .view(-1, layer.hc_mult, layer.hidden_size)
                .sum(dim=1)
            )
            if layer.hc_attn_fn_broadcast is None:
                layer.hc_attn_fn_broadcast = broadcast
            else:
                layer.hc_attn_fn_broadcast.copy_(broadcast)


def _linear_scale_param_name(vllm_config: VllmConfig, expert_dtype: str) -> str:
    """Parameter name the linear quant method registers for weight scales.

    Native MXFP8 checkpoints ([32, 32] blocks with MXFP4 experts) route linear
    layers through ModelOptLinearMethod, which registers `weight_scale`;
    block-FP8 linear layers register `weight_scale_inv`.
    """
    use_mxfp8 = (
        getattr(vllm_config.quant_config, "weight_block_size", None) == [32, 32]
        and expert_dtype == "fp4"
    )
    return "weight_scale" if use_mxfp8 else "weight_scale_inv"


def _make_deepseek_v4_weights_mapper(
    expert_dtype: str, linear_scale_name: str = "weight_scale_inv"
) -> WeightsMapper:
    if expert_dtype == "fp4":
        # MXFP4 experts use Mxfp4MoEMethod, which registers scales as
        # ``w{1,2,3}_weight_scale`` (no _inv suffix). Linear scales use the
        # parameter name registered by their quantization method.
        scale_regex = {
            re.compile(r"(\.experts\.\d+\.w[123])\.scale$"): r"\1.weight_scale",
            # The ``embed.weight`` -> ``embed_tokens.weight`` suffix rule
            # renames the engram fp8 table but not its scale; route the
            # scale explicitly to the same module.
            re.compile(r"(engram\.embed)\.scale$"): r"\1_tokens.weight_scale_inv",
            # Quark exports spell the same tensor ``embed.weight_scale``,
            # which the ``\.scale$`` rules never match.
            re.compile(
                r"(engram\.embed)\.weight_scale$"
            ): r"\1_tokens.weight_scale_inv",
            re.compile(r"\.scale$"): f".{linear_scale_name}",
        }
    else:
        # FP8 experts use Fp8MoEMethod (block_quant=True), which registers
        # scales as ``w{13,2}_weight_scale_inv``. Map all ``.scale`` keys
        # there.
        scale_regex = {
            # Same engram reroute as the fp4 branch above.
            re.compile(r"(engram\.embed)\.scale$"): r"\1_tokens.weight_scale_inv",
            # Quark exports spell the same tensor ``embed.weight_scale``,
            # which the ``\.scale$`` rules never match.
            re.compile(
                r"(engram\.embed)\.weight_scale$"
            ): r"\1_tokens.weight_scale_inv",
            re.compile(r"\.scale$"): f".{linear_scale_name}",
        }
    return WeightsMapper(
        orig_to_new_prefix={
            "layers.": "model.layers.",
            "embed.": "model.embed.",
            "norm.": "model.norm.",
            "mtp.": "model.mtp.",
        },
        orig_to_new_regex=scale_regex,
        orig_to_new_suffix={
            "head.weight": "lm_head.weight",
            "embed.weight": "embed_tokens.weight",
            ".ffn.gate.bias": ".ffn.gate.e_score_correction_bias",
        },
        orig_to_new_substr={
            ".shared_experts.w2": ".shared_experts.down_proj",
            "mtp.": None,
            # The v4.1 checkpoint declares the VL arch even for text-only
            # use; the text backbone drops the vision-tower weights.
            "vision.": None,
            "aligner.": None,
            "image_": None,
        },
    )


class DeepseekV4MixtureOfExperts(MixtureOfExperts):
    moe_mlp_layers: list["DeepseekV4MoE"]

    def extract_moe_parameters(self, example_moe: "DeepseekV4MoE | None") -> None:
        if example_moe is None:
            self.num_moe_layers = 0
            self.num_expert_groups = 0
            self.num_logical_experts = 0
            self.num_physical_experts = 0
            self.num_local_physical_experts = 0
            self.num_routed_experts = 0
            self.num_shared_experts = 0
            self.num_redundant_experts = 0
            return
        self.num_logical_experts = example_moe.n_logical_experts
        self.num_physical_experts = example_moe.n_physical_experts
        self.num_local_physical_experts = example_moe.n_local_physical_experts
        self.num_routed_experts = example_moe.n_routed_experts
        self.num_shared_experts = example_moe.n_shared_experts
        self.num_redundant_experts = example_moe.n_redundant_experts

    def initial_physical_to_logical_map(self) -> torch.Tensor | None:
        """The EPLB initial placement (`EPLBConfig.initial_placement`) the
        MegaMoE experts loaded their weights in, or None for the default."""
        rows = [getattr(moe.experts, "phys2log", None) for moe in self.moe_mlp_layers]
        if not rows or all(r is None for r in rows):
            return None
        assert all(r is not None for r in rows)
        return torch.from_numpy(np.stack(rows))

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        assert self.num_local_physical_experts == num_local_physical_experts
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for moe in self.moe_mlp_layers:
            moe.n_local_physical_experts = num_local_physical_experts
            moe.n_physical_experts = num_physical_experts
            moe.n_redundant_experts = self.num_redundant_experts
            moe.experts.update_expert_map()


class DeepseekV41LLMForCausalLM(
    nn.Module,
    SupportsPP,
    SupportsEagle3,
    SupportsLoRA,
    DeepseekV4MixtureOfExperts,
):
    model_cls = DeepseekV4Model

    # Default mapper assumes the original FP4-expert checkpoint layout.
    # Overridden per-instance in __init__ when expert_dtype != "fp4".
    hf_to_vllm_mapper = _make_deepseek_v4_weights_mapper("fp4")

    packed_modules_mapping = {
        "gate_up_proj": ["w1", "w3"],
        "fused_wqa_wkv": ["wq_a", "wkv"],
        "fused_wkv_wgate": ["wkv", "wgate"],
    }

    # The MTP draft head is not LoRA-adapted.
    lora_skip_prefixes = ["mtp."]

    quantized_lm_head: ParallelLMHead | None = None

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()

        config = vllm_config.model_config.hf_config
        self.config = config
        expert_dtype = getattr(config, "expert_dtype", "fp4")
        self.hf_to_vllm_mapper = _make_deepseek_v4_weights_mapper(
            expert_dtype, _linear_scale_param_name(vllm_config, expert_dtype)
        )

        self.model = self.model_cls(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        if any(
            getattr(
                getattr(layer, "ffn", None),
                "is_fused_shared_expert_enabled",
                False,
            )
            for layer in self.model.layers
        ):
            raise NotImplementedError(
                "DeepSeek-V4.1 AMD fused shared experts are not supported yet; "
                "please open an issue."
            )
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (  # type: ignore[method-assign]
            self.model.make_empty_intermediate_tensors
        )

        self.set_moe_parameters()

    def set_moe_parameters(self) -> None:
        self.num_expert_groups = getattr(self.config, "n_group", 1)
        self.num_moe_layers = self.config.num_hidden_layers
        self.moe_layers: list[nn.Module] = []
        self.moe_mlp_layers: list[DeepseekV4MoE] = []
        example_moe: DeepseekV4MoE | None = None
        for layer in self.model.layers:
            if isinstance(layer, PPMissingLayer):
                continue
            if not isinstance(layer, DeepseekV4DecoderLayer):
                continue
            if isinstance(layer.ffn, DeepseekV4MoE):
                example_moe = layer.ffn
                self.moe_mlp_layers.append(layer.ffn)
                self.moe_layers.append(layer.ffn.experts)

        self.num_moe_layers = len(self.moe_layers)
        self.extract_moe_parameters(example_moe)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def use_quantized_lm_head(self, head: ParallelLMHead) -> None:
        object.__setattr__(self, "quantized_lm_head", head)

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        head = self.quantized_lm_head or self.lm_head
        # amd_kernels route `lm_head` (gemm.bf16_gemm)
        logits = akr_draft.lm_head_logits(self.logits_processor, head, hidden_states)
        if logits is None:
            logits = self.logits_processor(head, hidden_states)
        return logits

    def compute_logits_local(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        head = self.quantized_lm_head or self.lm_head
        return self.logits_processor(head, hidden_states, skip_gather=True)

    @staticmethod
    def get_model_state_cls():
        if envs.VLLM_DSV41_EXPERT_COUNTS:
            from .expert_counts import ExpertCountsModelState

            return ExpertCountsModelState
        from .model_state import DeepseekV41RocmModelState

        return DeepseekV41RocmModelState

    @property
    def token_lookback_depth(self) -> int:
        """Tokens before a chunk start the engram hash needs; the model runner
        passes them as `lookback_token_ids`."""
        engram_hash = self.model.engram_hash
        return engram_hash.lookback_depth if engram_hash is not None else 0

    @property
    def decoder_replay_layers(self) -> DecoderReplayLayers | None:
        return self.model.decoder_replay_layers

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        lookback_token_ids: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        hidden_states = self.model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            lookback_token_ids=lookback_token_ids,
        )
        return hidden_states

    def get_mtp_target_hidden_states(self) -> torch.Tensor | None:
        """Pre-collapse residual stream buffer (max_num_batched_tokens,
        hc_mult * hidden_size) for the MTP draft model. Populated by
        forward(); valid after each target step."""
        return getattr(self.model, "_mtp_hidden_buffer", None)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)

    def process_weights_after_loading(self) -> None:
        self.model.finalize_mega_moe_weights()
        _apply_dsv41_non_bos_guard(self.model)
        self.model.finalize_mhc_broadcast_weights()
        akr_hooks.run_post_load(self)

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return self.model.get_expert_mapping()
