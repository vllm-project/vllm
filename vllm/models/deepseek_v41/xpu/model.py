# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""XPU DeepSeek-V4.1 text model.

Follows the SM120 execution path of `nvidia/model.py` (delayed / shifted
mHC without the SM100 overlap stream, dense indexer, Engram) with the V4.0
XPU MoE. Text only: vision-tower weights are dropped.
"""

import typing
from collections.abc import Callable, Iterable
from itertools import islice

import regex as re
import torch
import torch.nn as nn

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.distributed import (
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from vllm.forward_context import (
    get_forward_context,
    is_forward_context_available,
)
from vllm.logger import init_logger
from vllm.model_executor.kernels.mhc.torch import mhc_pre_delayed_torch
from vllm.model_executor.kernels.mhc.triton import hc_collapse_triton
from vllm.model_executor.layers.fused_moe import fused_moe_make_expert_params_mapping
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mhc import MHCPostOp
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    SupportsEagle3,
    SupportsHCSP,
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
from vllm.model_executor.utils import get_runtime_scratch_device
from vllm.models.common.ops.sequence_parallel import (
    sp_all_gather,
    sp_padding_mask,
    sp_reduce_scatter,
    sp_shard,
)
from vllm.models.deepseek_v4.xpu.model import (
    DeepseekV4MoE,
    make_deepseek_v4_expert_params_mapping,
)
from vllm.models.deepseek_v4.xpu.ops.sequence_parallel import (
    get_full_num_tokens,
    get_hc_sp_min_tokens,
    is_hc_sequence_parallel_enabled,
    is_hc_sp_active,
    is_hc_sp_sharded,
    sp_combine,
    sp_gather,
    update_hc_sp_state,
)
from vllm.sequence import IntermediateTensors
from vllm.utils.math_utils import cdiv
from vllm.v1.worker.ubatching import dbo_current_ubatch_id

from ..common.engram import EngramLayout, NgramHashState, gather_engram_hashes
from ..decoder_replay_layers import DecoderReplayLayers
from . import shardq
from .engram import Engram
from .xpu_sparse import DeepseekV41XPUAttention

if typing.TYPE_CHECKING:
    from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWAMetadata

logger = init_logger(__name__)


def _xpu_ops():
    from vllm._xpu_ops import xpu_ops

    return xpu_ops


def _deepklox_available() -> bool:
    from vllm._xpu_ops import _DEEPKLOX_AVAILABLE

    return _DEEPKLOX_AVAILABLE


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    xf = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return (xf * weight.float()).to(x.dtype)


class DeepseekV41XPUDecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str,
        topk_indices_buffer: torch.Tensor | None = None,
        aux_stream_list: list | None = None,
        candidate_block_buffer: torch.Tensor | None = None,
        engram_layout: EngramLayout | None = None,
    ):
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.hidden_size = config.hidden_size
        is_draft_layer = extract_layer_index(prefix) >= config.num_hidden_layers
        # DSpark draft layers run on the full token batch.
        self.use_hc_sequence_parallel = not is_draft_layer and (
            is_hc_sequence_parallel_enabled(vllm_config, shardq)
        )
        self.use_sequence_parallel = self.use_hc_sequence_parallel and (
            vllm_config.parallel_config.use_sequence_parallel_moe
        )

        self.engram: Engram | None = None
        if engram_layout is not None:
            layer_id = extract_layer_index(prefix)
            if layer_id in engram_layout.layer_ids:
                self.engram = Engram(
                    config,
                    vllm_config.quant_config,
                    engram_layout,
                    engram_layout.layer_ids.index(layer_id),
                    use_sequence_parallel=False,
                    prefix=f"{prefix}.engram",
                )

        self.rms_norm_eps = config.rms_norm_eps
        self.attn = DeepseekV41XPUAttention(
            vllm_config,
            prefix=f"{prefix}.attn",
            topk_indices_buffer=topk_indices_buffer,
            aux_stream_list=aux_stream_list,
            candidate_block_buffer=candidate_block_buffer,
        )

        if self.use_sequence_parallel:
            self.attn.wo_b.reduce_results = False

        n_routed_experts = n_activated_experts = None
        # DSpark draft layers (ids past the backbone) use their own MoE size.
        if is_draft_layer:
            n_routed_experts = getattr(config, "dspark_n_routed_experts", None)
            n_activated_experts = getattr(config, "dspark_num_experts_per_tok", None)
        self.ffn = DeepseekV4MoE(
            vllm_config,
            prefix=f"{prefix}.ffn",
            n_routed_experts=n_routed_experts,
            n_activated_experts=n_activated_experts,
            use_sequence_parallel=self.use_sequence_parallel,
            reduce_results=not self.use_hc_sequence_parallel,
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
            torch.empty((mix_hc, hc_dim), dtype=torch.float32), requires_grad=False
        )
        self.hc_attn_fn_broadcast: torch.Tensor | None = None
        self.hc_ffn_fn = nn.Parameter(
            torch.empty((mix_hc, hc_dim), dtype=torch.float32), requires_grad=False
        )
        self.hc_attn_base = nn.Parameter(
            torch.empty(mix_hc, dtype=torch.float32), requires_grad=False
        )
        self.hc_ffn_base = nn.Parameter(
            torch.empty(mix_hc, dtype=torch.float32), requires_grad=False
        )
        self.hc_attn_scale = nn.Parameter(
            torch.empty(3, dtype=torch.float32), requires_grad=False
        )
        self.hc_ffn_scale = nn.Parameter(
            torch.empty(3, dtype=torch.float32), requires_grad=False
        )
        self.mhc_post = MHCPostOp()

    def _mhc_pre(
        self,
        residual: torch.Tensor,
        fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        norm: RMSNorm,
        pre_mix: torch.Tensor | None = None,
        x: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """`mhc_pre_delayed_tilelang` (SM120 pre) with the fused RMSNorm."""
        if _deepklox_available():
            assert x is None
            return _xpu_ops().mhc_pre_delayed(
                residual,
                fn,
                hc_scale,
                hc_base,
                self.rms_norm_eps,
                self.hc_eps,
                self.hc_eps,
                self.hc_post_alpha,
                self.hc_sinkhorn_iters,
                pre_mix=pre_mix,
                norm_weight=norm.weight,
                norm_eps=norm.variance_epsilon,
            )
        logger.warning_once(
            "DeepSeek V4.1 XPU: delayed mHC pre uses the torch reference "
            "(no XPU mhc_pre_delayed kernel yet)."
        )
        post, comb, layer_input, next_pre = mhc_pre_delayed_torch(
            residual,
            fn,
            hc_scale,
            hc_base,
            self.rms_norm_eps,
            self.hc_eps,
            self.hc_eps,
            self.hc_post_alpha,
            self.hc_sinkhorn_iters,
            pre_mix=pre_mix,
            x=x,
        )
        layer_input = _rms_norm(layer_input, norm.weight, norm.variance_epsilon)
        return post, comb.contiguous(), layer_input, next_pre.contiguous()

    def _mhc_post_pre(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post_mix: torch.Tensor,
        res_mix: torch.Tensor,
        fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        norm: RMSNorm,
        pre_mix: torch.Tensor | None,
        capture_aux: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """`mhc_shifted_post_pre` on SM120: post, then the delayed pre."""
        if _deepklox_available():
            residual, post_mix, res_mix, layer_input, next_pre = (
                _xpu_ops().mhc_fused_post_pre_delayed(
                    x,
                    residual,
                    post_mix,
                    res_mix,
                    fn,
                    hc_scale,
                    hc_base,
                    self.rms_norm_eps,
                    self.hc_eps,
                    self.hc_eps,
                    self.hc_post_alpha,
                    self.hc_sinkhorn_iters,
                    pre_mix=pre_mix,
                    norm_weight=norm.weight,
                    norm_eps=norm.variance_epsilon,
                )
            )
            aux = residual.mean(dim=1) if capture_aux else None
            return residual, post_mix, res_mix, layer_input, next_pre, aux
        residual = self.mhc_post(x, residual, post_mix, res_mix)
        aux = residual.mean(dim=1) if capture_aux else None
        post_mix, res_mix, layer_input, next_pre = self._mhc_pre(
            residual, fn, hc_scale, hc_base, norm, pre_mix=pre_mix
        )
        return residual, post_mix, res_mix, layer_input, next_pre, aux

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
        *,
        capture_previous_aux: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        previous_aux: torch.Tensor | None = None
        # Each sublayer collapses its input with the *previous* sublayer's
        # pre-mix: attention uses the one carried in, the FFN this layer's
        # attention pre-mix.
        if residual is None:
            if x.dim() == 2:
                # First layer: embedding broadcast to hc copies, copy 0 selected.
                residual = x.unsqueeze(1).expand(-1, self.hc_mult, -1).contiguous()
                if _deepklox_available():
                    # The kernel reads the expanded residual: full fn, no x.
                    entry_fn, entry_x = self.hc_attn_fn, None
                else:
                    assert self.hc_attn_fn_broadcast is not None
                    entry_fn, entry_x = self.hc_attn_fn_broadcast, x
                post_mix, res_mix, x, attn_pre = self._mhc_pre(
                    residual,
                    entry_fn,
                    self.hc_attn_scale,
                    self.hc_attn_base,
                    self.attn_norm,
                    x=entry_x,
                )
            else:
                residual = x
                post_mix, res_mix, x, attn_pre = self._mhc_pre(
                    residual,
                    self.hc_attn_fn,
                    self.hc_attn_scale,
                    self.hc_attn_base,
                    self.attn_norm,
                    pre_mix=pre_mix,
                )
        elif self.engram is not None and engram_hashes is not None:
            # Engram injects between the previous post and this block's pre.
            previous_post = self.mhc_post(x, residual, post_mix, res_mix)
            if capture_previous_aux:
                previous_aux = previous_post.mean(dim=1)
            # Engram works on the full token batch.
            sp_sharded = is_hc_sp_sharded()
            num_tokens = positions.shape[0]
            residual = self.engram(
                sp_gather(previous_post, sp_sharded, num_tokens),
                engram_hashes[:, self.engram.layer_hash_index],
                engram_mask,
            )
            if sp_sharded:
                residual = sp_shard(residual)
            post_mix, res_mix, x, attn_pre = self._mhc_pre(
                residual,
                self.hc_attn_fn,
                self.hc_attn_scale,
                self.hc_attn_base,
                self.attn_norm,
                pre_mix=pre_mix,
            )
        else:
            residual, post_mix, res_mix, x, attn_pre, previous_aux = self._mhc_post_pre(
                x,
                residual,
                post_mix,
                res_mix,
                self.hc_attn_fn,
                self.hc_attn_scale,
                self.hc_attn_base,
                self.attn_norm,
                pre_mix,
                capture_aux=capture_previous_aux,
            )

        if self.attn.uses_fused_sp_shardq():
            x = tensor_model_parallel_all_gather(
                self.attn.forward_sp_shardq(positions, x), dim=0
            )[: positions.shape[0]]
        else:
            # MoE SP keeps small batches sharded without AG-GEMM/GEMM-RS.
            gather_attn = self.use_sequence_parallel and not is_hc_sp_active()
            if gather_attn:
                x = sp_all_gather(x)[: positions.shape[0]]
            x = self.attn(positions, x, None)
            if gather_attn:
                x = sp_reduce_scatter(x)
            elif self.attn.use_sp_shardq:
                x = tensor_model_parallel_all_reduce(x)
        residual, post_mix, res_mix, x, ffn_pre, _ = self._mhc_post_pre(
            x,
            residual,
            post_mix,
            res_mix,
            self.hc_ffn_fn,
            self.hc_ffn_scale,
            self.hc_ffn_base,
            self.ffn_norm,
            attn_pre,
        )
        if self.use_sequence_parallel:
            x = self.ffn(x, input_ids)
        else:
            sp_sharded = is_hc_sp_sharded()
            x = sp_gather(x, sp_sharded, positions.shape[0])
            x = sp_combine(
                self.ffn(x, input_ids), self.ffn.skip_final_all_reduce, sp_sharded
            )
        return x, residual, post_mix, res_mix, ffn_pre, previous_aux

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
        # The replay batch rules out Engram here.
        assert self.engram is None
        *_, x, _, _ = self._mhc_post_pre(
            x,
            residual,
            post_mix,
            res_mix,
            self.hc_attn_fn,
            self.hc_attn_scale,
            self.hc_attn_base,
            self.attn_norm,
            pre_mix,
        )
        self.attn.forward_kv(positions, x)


class DeepseekV41XPUModel(nn.Module, EagleModelMixin):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        # The V4.0 XPU MoE reads this; V4.1 has no hash-routed layers.
        if not hasattr(config, "num_hash_layers"):
            config.num_hash_layers = 0
        self.config = config
        self.vllm_config = vllm_config
        self.quant_config = vllm_config.quant_config
        self.vocab_size = config.vocab_size
        self.hc_mult = config.hc_mult
        self.rms_norm_eps = config.rms_norm_eps
        self.use_hc_sequence_parallel = is_hc_sequence_parallel_enabled(
            vllm_config, shardq
        )
        self.use_sequence_parallel = self.use_hc_sequence_parallel and (
            vllm_config.parallel_config.use_sequence_parallel_moe
        )
        self.hc_sp_min_tokens = get_hc_sp_min_tokens(vllm_config)

        # Three aux streams shared by every layer, matching the CUDA model.
        # DeepseekV4Attention uses streams 0/1 for the lighter input GEMMs
        # (compressor kv_score, indexer.weights_proj) and stream 0 for the
        # compressor overlap in _prepare_and_attn.
        aux_stream_list = [torch.xpu.Stream() for _ in range(3)]

        # Reserved topk indices buffer for all Indexer layers to reuse.
        scratch_device = get_runtime_scratch_device()
        self.topk_indices_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            config.index_topk,
            dtype=torch.int32,
            device=scratch_device,
        )
        # Two-level candidate filtering, published by candidate_source_layer_id.
        candidate_source_layer = getattr(config, "candidate_source_layer_id", -1)
        candidate_topk_blocks = getattr(config, "candidate_topk_blocks", 0)
        if candidate_source_layer >= 0 and candidate_topk_blocks > 0:
            self.candidate_block_buffer: torch.Tensor | None = torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                candidate_topk_blocks,
                dtype=torch.int32,
                device=scratch_device,
            )
        else:
            self.candidate_block_buffer = None

        if get_pp_group().is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                quant_config=self.quant_config,
                prefix=f"{prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = PPMissingLayer()

        self.engram_layout = EngramLayout.from_config(config)
        engram_config = vllm_config.engram_config
        if engram_config is not None and (
            engram_config.dp_shared_memory or engram_config.use_thp
        ):
            raise NotImplementedError(
                "DeepSeek V4.1 Engram DP-shared tables / THP (cudaHostRegister) "
                "are not supported on XPU."
            )

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: DeepseekV41XPUDecoderLayer(
                vllm_config,
                prefix=prefix,
                topk_indices_buffer=self.topk_indices_buffer,
                aux_stream_list=aux_stream_list,
                candidate_block_buffer=self.candidate_block_buffer,
                engram_layout=self.engram_layout,
            ),
            prefix=f"{prefix}.layers",
        )

        # The n-gram hash keeps a slot-keyed rolling store of compressed ids,
        # keyed off the first local layer's sliding-window KV cache.
        self.engram_hash: NgramHashState | None = None
        self.engram_swa_prefix: str | None = None
        if self.engram_layout is not None and any(
            isinstance(layer, DeepseekV41XPUDecoderLayer) and layer.engram is not None
            for layer in islice(self.layers, self.start_layer, self.end_layer)
        ):
            first_layer = self.layers[self.start_layer]
            swa_cache_module = first_layer.attn.swa_cache_layer
            self.engram_hash = NgramHashState(
                vllm_config, self.engram_layout, swa_cache_module
            )
            self.engram_swa_prefix = swa_cache_module.prefix

        if get_pp_group().is_last_rank:
            self.norm = RMSNorm(config.hidden_size, self.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()

        # Decoder-side SWA bounded replay: in eager prefill steps the layers past
        # the last KV source run on each request's trailing window only
        # (decoder_replay_layers.py).
        self.decoder_replay_layers: DecoderReplayLayers | None = None
        self.decoder_replay_start = self.end_layer
        cut = max(getattr(config, "kv_source_layer_ids", None) or [self.end_layer])
        if (
            cut < self.end_layer - 1
            and self._decoder_replay_supported(vllm_config, cut)
            and self.layers[cut].attn.swa_cache_layer.bounded_replay
        ):
            assert self.layers[cut].attn.compress_ratio <= 1
            # The last KV source writes every row's KV, then replays.
            self.decoder_replay_start = cut
            # The attention metadata keys the replay layers read.
            metadata_prefixes = set()
            for layer in islice(self.layers, cut, self.end_layer):
                attn = typing.cast(DeepseekV41XPUDecoderLayer, layer).attn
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
        elif self.use_sequence_parallel:
            reason = "MoE sequence parallelism requires sharded replay rows"
        elif parallel_config.use_ubatching:
            reason = (
                "the replay-layer batch shrinks per rank, which microbatching "
                "cannot follow"
            )
        elif parallel_config.prefill_context_parallel_size > 1:
            reason = "prefill context parallelism is not supported on XPU"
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

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def make_empty_intermediate_tensors(
        self, batch_size: int, dtype: torch.dtype, device: torch.device
    ) -> IntermediateTensors:
        rows = batch_size
        if self.use_sequence_parallel:
            rows = cdiv(batch_size, get_tensor_model_parallel_world_size())
        return IntermediateTensors(
            {
                "hidden_states": torch.zeros(
                    (rows, self.hc_mult, self.config.hidden_size),
                    dtype=dtype,
                    device=device,
                ),
                "pre_mix": torch.zeros(
                    (rows, self.hc_mult), dtype=torch.float32, device=device
                ),
            }
        )

    def _uses_engram_dp(self) -> bool:
        """True when a local Engram table is sharded on the Engram DP group.

        The embedding decides (today: `cpu_offload` and `dp_size > 1`).
        Hash gather and dummy participation follow that one flag.
        """
        for layer in self.layers:
            engram = getattr(layer, "engram", None)
            if engram is not None:
                return engram.embed_tokens.uses_engram_dp()
        return False

    def _engram_hashes(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        lookback_token_ids: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Engram n-gram hashes for the whole batch; None on profile runs."""
        if (
            self.engram_hash is None
            or input_ids is None
            or not is_forward_context_available()
        ):
            return None, None
        dp_sharded = self._uses_engram_dp()
        attn_metadata = get_forward_context().attn_metadata
        if isinstance(attn_metadata, list):
            attn_metadata = attn_metadata[dbo_current_ubatch_id()]
        engram_hashes = None
        if isinstance(attn_metadata, dict) and self.engram_hash.ensure_cache():
            assert self.engram_swa_prefix is not None
            swa_metadata = typing.cast(
                "DeepseekSparseSWAMetadata", attn_metadata[self.engram_swa_prefix]
            )
            # Text only: no image-span tokens break n-grams or close the gate.
            dead = torch.zeros_like(input_ids, dtype=torch.bool)
            if lookback_token_ids is None:
                raise NotImplementedError(
                    "engram needs `lookback_token_ids` from the model runner"
                )
            engram_hashes = self.engram_hash(
                input_ids,
                positions,
                swa_metadata.query_start_loc,
                dead,
                lookback_token_ids,
                torch.zeros_like(lookback_token_ids, dtype=torch.bool),
            )
        elif dp_sharded:
            # A rank that skips the hash still has to enter the DP collectives.
            engram_hashes, _keep = self.engram_hash.dummy_hashes(input_ids)
        if engram_hashes is None:
            return None, None
        to_prepare = (
            gather_engram_hashes(engram_hashes) if dp_sharded else engram_hashes
        )
        for layer in islice(self.layers, self.start_layer, self.end_layer):
            if layer.engram is not None:
                layer.engram.prepare_embeddings(
                    to_prepare[:, layer.engram.layer_hash_index]
                )
        return engram_hashes, None

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
        lookback_token_ids: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        pre_mix: torch.Tensor | None = None
        if get_pp_group().is_first_rank:
            hidden_states = (
                inputs_embeds
                if inputs_embeds is not None
                else self.embed_input_ids(input_ids)
            )
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            pre_mix = intermediate_tensors["pre_mix"]

        engram_hashes, engram_mask = self._engram_hashes(
            input_ids, positions, lookback_token_ids
        )

        full_num_tokens = positions.shape[0]
        sp_sharded = update_hc_sp_state(
            self.use_sequence_parallel,
            self.use_hc_sequence_parallel,
            full_num_tokens,
            self.hc_sp_min_tokens,
        )
        if self.use_sequence_parallel:
            if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
                forward_context = get_forward_context()
                forward_context.is_padding = sp_padding_mask(
                    forward_context.is_padding, positions
                )
            input_ids = sp_shard(input_ids)
        if sp_sharded and get_pp_group().is_first_rank:
            hidden_states = sp_shard(hidden_states)

        residual = post_mix = res_mix = None
        aux_hidden_by_layer: dict[int, torch.Tensor] = {}
        hidden_states, residual, post_mix, res_mix, pre_mix = self._run_layers(
            range(self.start_layer, self.decoder_replay_start),
            hidden_states,
            positions,
            input_ids,
            pre_mix,
            post_mix,
            res_mix,
            residual,
            aux_hidden_by_layer,
            engram_hashes,
            engram_mask,
        )
        late_aux: list[torch.Tensor] = []
        replay_layers = self.decoder_replay_layers
        if replay_layers is not None:
            if sp_sharded and replay_layers.uses_replay_batch():
                # KV writes and replay indices address the full batch. The
                # replay context runs the retained rows with plain TP.
                hidden_states = sp_all_gather(hidden_states)[:full_num_tokens]
                residual = sp_all_gather(residual)[:full_num_tokens]
                pre_mix = sp_all_gather(pre_mix)[:full_num_tokens]
                post_mix = sp_all_gather(post_mix)[:full_num_tokens]
                res_mix = sp_all_gather(res_mix)[:full_num_tokens]
                sp_sharded = False
            hidden_states, pre_mix, *late_aux = replay_layers(
                hidden_states,
                positions,
                input_ids,
                pre_mix,
                post_mix,
                res_mix,
                residual,
            )
        else:
            hidden_states, residual, post_mix, res_mix, pre_mix = self._run_layers(
                range(self.decoder_replay_start, self.end_layer),
                hidden_states,
                positions,
                input_ids,
                pre_mix,
                post_mix,
                res_mix,
                residual,
                aux_hidden_by_layer,
                engram_hashes,
                engram_mask,
            )
            hidden_states = self._collapse(
                hidden_states,
                residual,
                post_mix,
                res_mix,
                aux_hidden_by_layer,
            )

        if not get_pp_group().is_last_rank:
            return IntermediateTensors(
                {"hidden_states": hidden_states, "pre_mix": pre_mix}
            )

        # Collapse the hc copies with the last FFN's pre-mix (v4.1 has no
        # learned hc_head).
        assert pre_mix is not None
        hidden_states = hc_collapse_triton(hidden_states, pre_mix)
        hidden_states = self.norm(hidden_states)
        hidden_states = sp_gather(hidden_states, sp_sharded, full_num_tokens)
        aux_hidden_states = [
            aux_hidden_by_layer[layer_id]
            for layer_id in self.aux_hidden_state_layers
            if layer_id in aux_hidden_by_layer
        ] + late_aux
        if aux_hidden_states:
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
        aux_hidden_by_layer: dict[int, torch.Tensor],
        engram_hashes: torch.Tensor | None = None,
        engram_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # Every layer's post runs inside the next layer's fused pre, so aux
        # hidden states are read back from there instead of recomputed.
        for idx in layer_ids:
            hidden_states, residual, post_mix, res_mix, pre_mix, previous_aux = (
                self.layers[idx](
                    hidden_states,
                    positions,
                    input_ids,
                    pre_mix,
                    post_mix,
                    res_mix,
                    residual,
                    engram_hashes,
                    engram_mask,
                    capture_previous_aux=idx in self.aux_hidden_state_layers,
                )
            )
            if previous_aux is not None:
                # idx is the one-based id of the layer whose post this is.
                aux_hidden_by_layer[idx] = self._gather_aux(previous_aux)
        assert residual is not None and post_mix is not None
        assert res_mix is not None and pre_mix is not None
        return hidden_states, residual, post_mix, res_mix, pre_mix

    def _collapse(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        post_mix: torch.Tensor,
        res_mix: torch.Tensor,
        aux_hidden_by_layer: dict[int, torch.Tensor],
    ) -> torch.Tensor:
        # The last layer has no successor to fold its post into.
        hidden_states = self.layers[self.end_layer - 1].mhc_post(
            hidden_states, residual, post_mix, res_mix
        )
        if self.end_layer in self.aux_hidden_state_layers:
            aux_hidden_by_layer[self.end_layer] = self._gather_aux(
                hidden_states.mean(dim=1)
            )
        return hidden_states

    @staticmethod
    def _gather_aux(aux: torch.Tensor) -> torch.Tensor:
        if not is_hc_sp_sharded():
            return aux
        return sp_gather(aux, True, get_full_num_tokens())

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
        """Layers `decoder_replay_start`.. on the given rows; returns their output,
        the last FFN's pre-mix and the aux hidden states they capture."""
        aux_hidden_by_layer: dict[int, torch.Tensor] = {}
        hidden_states, residual, post_mix, res_mix, pre_mix = self._run_layers(
            range(self.decoder_replay_start, self.end_layer),
            hidden_states,
            positions,
            input_ids,
            pre_mix,
            post_mix,
            res_mix,
            residual,
            aux_hidden_by_layer,
        )
        hidden_states = self._collapse(
            hidden_states,
            residual,
            post_mix,
            res_mix,
            aux_hidden_by_layer,
        )
        return (
            hidden_states,
            pre_mix,
            *(
                aux_hidden_by_layer[layer_id]
                for layer_id in self.aux_hidden_state_layers
                if layer_id in aux_hidden_by_layer
            ),
        )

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

        tp_size = get_tensor_model_parallel_world_size()
        tp_rank = get_tensor_model_parallel_rank()
        n_local_head = self.config.num_attention_heads // tp_size
        head_rank_start = n_local_head * tp_rank
        head_rank_end = n_local_head * (tp_rank + 1)

        expert_mapping = self.get_expert_mapping()
        pad_shared_expert = (
            getattr(self.quant_config, "weight_block_size", None) is not None
        )

        for name, loaded_weight in weights:
            if name.startswith(("vision.", "aligner.", "image_")):
                continue
            if pad_shared_expert and ".shared_experts." in name:
                loaded_weight = self._pad_shared_expert_weight(
                    self.quant_config, name, loaded_weight
                )
            for param_name, weight_name, shard_id in stacked_params_mapping:
                if ".experts." in name or weight_name not in name:
                    continue
                name = name.replace(weight_name, param_name)
                if is_pp_missing_parameter(name, self):
                    break
                param = params_dict[name]
                param.weight_loader(param, loaded_weight, shard_id)
                loaded_params.add(name)
                break
            else:
                if ".experts." in name:
                    # E8M0 scales: keep the raw exponent bytes (copy_ would
                    # convert numerically).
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
                        param = params_dict[name_mapped]
                        weight_loader = typing.cast(
                            Callable[..., bool], param.weight_loader
                        )
                        if weight_loader(
                            param,
                            loaded_weight,
                            name_mapped,
                            shard_id=expert_shard_id,
                            expert_id=expert_id,
                            return_success=True,
                        ):
                            loaded_params.add(name_mapped)
                            break
                elif "attn_sink" in name:
                    if is_pp_missing_parameter(name, self):
                        continue
                    param = params_dict[name]
                    # Token-parallel attention replicates the sinks.
                    if param.shape[0] != loaded_weight.shape[0]:
                        loaded_weight = loaded_weight[head_rank_start:head_rank_end]
                    param[: loaded_weight.shape[0]].copy_(loaded_weight)
                    loaded_params.add(name)
                else:
                    if is_pp_missing_parameter(name, self):
                        continue
                    param = params_dict[name]
                    param_weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    param_weight_loader(param, loaded_weight)
                    loaded_params.add(name)
        return loaded_params

    @staticmethod
    def _pad_shared_expert_weight(quant_config, name, loaded_weight):
        """Zero-pad a block-FP8 shared-expert weight/scale on its intermediate
        axis so TP shards split into even, block-aligned slices."""
        block_size = quant_config.weight_block_size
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
        first_layer = next(iter(islice(self.layers, self.start_layer, self.end_layer)))
        if first_layer.ffn.use_mega_moe:
            return make_deepseek_v4_expert_params_mapping(self.config.n_routed_experts)
        return fused_moe_make_expert_params_mapping(
            self,
            ckpt_gate_proj_name="w1",
            ckpt_down_proj_name="w2",
            ckpt_up_proj_name="w3",
            num_experts=self.config.n_routed_experts,
        )

    def finalize_mega_moe_weights(self) -> None:
        for layer in islice(self.layers, self.start_layer, self.end_layer):
            layer.ffn.finalize_mega_moe_weights()

    def finalize_mhc_broadcast_weights(self) -> None:
        if not get_pp_group().is_first_rank or self.start_layer >= self.end_layer:
            return
        layer = self.layers[self.start_layer]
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
    """Native MXFP8 ([32, 32] + FP4 experts) linears register `weight_scale`;
    block-FP8 linears register `weight_scale_inv`."""
    use_mxfp8 = (
        getattr(vllm_config.quant_config, "weight_block_size", None) == [32, 32]
        and expert_dtype == "fp4"
    )
    return "weight_scale" if use_mxfp8 else "weight_scale_inv"


def _make_deepseek_v41_weights_mapper(
    expert_dtype: str, linear_scale_name: str
) -> WeightsMapper:
    expert_scale = "weight_scale" if expert_dtype == "fp4" else "weight_scale_inv"
    return WeightsMapper(
        orig_to_new_prefix={
            "layers.": "model.layers.",
            "embed.": "model.embed.",
            "norm.": "model.norm.",
            "mtp.": "model.mtp.",
        },
        orig_to_new_regex={
            re.compile(
                r"(\.experts\.\d+\.w[123]\.base_layer)\.scale$"
            ): rf"\1.{expert_scale}",
            re.compile(r"(\.experts\.\d+\.w[123])\.scale$"): rf"\1.{expert_scale}",
            re.compile(r"(engram\.embed)\.scale$"): r"\1_tokens.weight_scale_inv",
            re.compile(r"\.scale$"): f".{linear_scale_name}",
        },
        orig_to_new_suffix={
            "head.weight": "lm_head.weight",
            "embed.weight": "embed_tokens.weight",
            ".ffn.gate.bias": ".ffn.gate.e_score_correction_bias",
        },
        orig_to_new_substr={
            ".shared_experts.w2": ".shared_experts.down_proj",
            "mtp.": None,
            # Text only: drop the vision tower.
            "vision.": None,
            "aligner.": None,
            "image_": None,
            # Image-token router bias of the VL checkpoint; text routing ignores it.
            ".ffn.gate.bias_vl": None,
        },
    )


class DeepseekV41ForCausalLM(  # unref: ignore[unused-class]
    nn.Module, SupportsPP, SupportsEagle3, SupportsHCSP
):
    """Text-only DeepSeek-V4.1 on XPU."""

    packed_modules_mapping = {
        "gate_up_proj": ["w1", "w3"],
        "fused_wqa_wkv": ["wq_a", "wkv"],
        "fused_wkv_wgate": ["wkv", "wgate"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.config = config
        expert_dtype = getattr(config, "expert_dtype", "fp4")
        self.hf_to_vllm_mapper = _make_deepseek_v41_weights_mapper(
            expert_dtype, _linear_scale_param_name(vllm_config, expert_dtype)
        )
        self.model = DeepseekV41XPUModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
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

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    @staticmethod
    def get_model_state_cls():
        from ..nvidia.model_state import DeepseekV41ModelState

        return DeepseekV41ModelState

    @property
    def decoder_replay_layers(self) -> DecoderReplayLayers | None:
        return self.model.decoder_replay_layers

    @property
    def token_lookback_depth(self) -> int:
        """Tokens before a chunk start the engram hash needs; the model runner
        passes them as `lookback_token_ids`."""
        engram_hash = self.model.engram_hash
        return engram_hash.lookback_depth if engram_hash is not None else 0

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        lookback_token_ids: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | IntermediateTensors:
        return self.model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            lookback_token_ids=lookback_token_ids,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        loaded = loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
        self.model.finalize_mhc_broadcast_weights()
        return loaded

    def process_weights_after_loading(self) -> None:
        # Also reached under the dummy loader, which bypasses load_weights.
        self.model.finalize_mhc_broadcast_weights()
        self.model.finalize_mega_moe_weights()
        for module in self.modules():
            if isinstance(module, DeepseekV41XPUAttention) and module.use_sp_shardq:
                module.build_sp_shardq_weight_views()

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return self.model.get_expert_mapping()
