# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dense Muse Spark DSpark draft model for AMD ROCm GPUs."""

from collections.abc import Iterable
from copy import copy

import torch
import torch.nn as nn

from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    get_input_quant_key,
)
from vllm.model_executor.layers.linear import (
    LinearBase,
    ReplicatedLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.online.lm_head import (
    lm_head_padding_size,
    lm_head_quant_method,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8DynamicTokenSym,
)
from vllm.model_executor.layers.utils import dispatch_unquantized_gemm
from vllm.model_executor.layers.vocab_parallel_embedding import (
    DEFAULT_VOCAB_PADDING_SIZE,
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.interfaces import SupportsCombineOnTarget
from vllm.model_executor.models.qwen3_dflash import DFlashQwen3Model
from vllm.model_executor.models.qwen3_dspark import (
    DSparkConfidenceHead,
    DSparkMarkovHead,
    Qwen3DSparkForCausalLM,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    get_draft_quant_config,
    maybe_prefix,
)
from vllm.model_executor.utils import refill_derived
from vllm.models.muse_spark.amd.model import (
    MuseSparkDecoderLayer,
    TokenShard,
    _norm_residual_norm_fp8,
    norm_residual_then_norm,
)
from vllm.models.muse_spark.amd.mono.drafter import maybe_attach_drafter
from vllm.models.muse_spark.amd.ops import fused_markov
from vllm.models.muse_spark.amd.ops.fused_draft_head import MuseSparkFusedDraftHead
from vllm.models.muse_spark.amd.ops.fused_markov_sampling import (
    MuseSparkFusedMarkov,
    use_fused_markov_sampling,
)
from vllm.models.muse_spark.common.layers import (
    MuseSparkResidualStream,
    MuseSparkRMSNorm,
    materialize_residual_path_constants,
)
from vllm.models.muse_spark.common.ops.fused_rmsnorm import fused_rmsnorm_fwd
from vllm.transformers_utils.configs.muse_spark import MuseSparkDSparkConfig

logger = init_logger(__name__)

# Up to this many rows (decode and spec-verify batches), the draft fc runs on this
# rank's output columns of its replicated weight, followed by an all-gather.
FC_COLUMN_SHARD_MAX_ROWS = 1024


class MuseSparkDSparkDecoderLayer(MuseSparkDecoderLayer):
    """Dense Muse layer with the draft's materialized, gated FP32 residual."""

    def __init__(self, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config, prefix)
        config = vllm_config.model_config.hf_config
        self.self_attn.causal = True
        if (self.self_attn.rotary_emb is not None) != config.use_rope:
            raise ValueError(
                "Muse Spark DSpark layers must share their positional mode"
            )

    def after_attention(
        self,
        stream: torch.Tensor,
        attn_out: torch.Tensor,
        shard: TokenShard | None = None,
        fused: object = None,
    ) -> MuseSparkResidualStream:
        """Attention boundary and MLP, whose norm quantizes the input of an FP8
        gate_up_proj; the MLP boundary is returned unblended."""
        # The draft's rows are never token-sharded, and its MLP has no pooler to
        # fuse the attention output's all-reduce into (`fused`).
        assert shard is None and fused is None
        boundary = MuseSparkResidualStream(
            stream=stream,
            branch=attn_out,
            post_norm=self.post_attn_norm,
            connection=self.add_attn,
        )
        out = None
        if get_input_quant_key(self.feed_forward.gate_up_proj) == kFp8DynamicTokenSym:
            out = _norm_residual_norm_fp8(boundary, self.pre_ffn_norm, out_dtype=None)
        if out is None:
            mlp_in, stream = norm_residual_then_norm(
                boundary, self.pre_ffn_norm, out_dtype=self.default_dtype
            )
        else:
            _, stream, xq, xs = out
            mlp_in = QuantizedActivation(
                data=xq,
                scale=xs.view(-1, 1),
                orig_dtype=self.default_dtype,
                orig_shape=attn_out.shape,
                quant_key=kFp8DynamicTokenSym,
            )
        return MuseSparkResidualStream(
            stream=stream,
            branch=self.feed_forward(mlp_in),
            post_norm=self.post_ffn_norm,
            connection=self.add_ffn,
        )


def _weight_rows(linear: LinearBase, start: int, end: int) -> torch.Tensor:
    """Output rows `[start, end)` of a linear's weight in its parameter dtype.

    A quantized weight is dequantized by running the layer's own method on the
    identity. This is exact for methods with dynamic activation scales (the
    online methods), whatever the weight layout or scales; a static activation
    scale would round the identity.
    """
    if linear.weight.dtype == linear.params_dtype:
        return linear.weight[start:end]
    eye = torch.eye(
        linear.input_size_per_partition,
        dtype=linear.params_dtype,
        device=linear.weight.device,
    )
    return linear.quant_method.apply(linear, eye)[:, start:end].t()


@support_torch_compile
class MuseSparkDSparkModel(DFlashQwen3Model):
    """Muse draft backbone with independently cached context K/V."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        start_layer_id: int = 0,
        prefix: str = "",
    ) -> None:
        nn.Module.__init__(self)
        # DFlashQwen3Model.__init__ is skipped: its load_weights reads this
        # (the MXFP8 context K/V projection, which these BF16 layers lack).
        self._context_kv_proj = None
        # derived from the weights after loading, refilled in place on reloads
        self._stacked_kv_weight: torch.Tensor
        assert vllm_config.speculative_config is not None
        config = vllm_config.speculative_config.draft_model_config.hf_config
        if not isinstance(config, MuseSparkDSparkConfig):
            raise TypeError("MuseSparkDSparkModel requires MuseSparkDSparkConfig")
        self.config = config
        self.default_dtype = torch.get_default_dtype()
        self.vocab_size = config.vocab_size
        self.quant_config = get_draft_quant_config(vllm_config)
        self.use_aux_hidden_state = True
        self.target_layer_ids = tuple(config.target_layer_ids)
        # Avoid rerunning VllmConfig validation against the target's shared configs.
        draft_config = copy(vllm_config)
        draft_config.model_config = vllm_config.speculative_config.draft_model_config
        draft_config.quant_config = self.quant_config

        extra = vllm_config.additional_config
        if vllm_config.kernel_config.monokernel or (
            isinstance(extra, dict)
            and extra.get("decode_backend") == "latency_specialized"
        ):
            logger.warning_once(
                "The Muse Spark specialized decode (monokernel) is not supported "
                "on ROCm for the DSpark draft; the draft keeps its stock layers "
                "and Markov loop."
            )

        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )
        self.mask_token_id = config.mask_token_id
        self.register_buffer(
            "mask_embedding",
            torch.zeros(config.hidden_size, dtype=vllm_config.model_config.dtype),
            persistent=False,
        )
        self.has_separate_mask_embedding = False
        self.fc = ReplicatedLinear(
            input_size=config.target_hidden_size * len(self.target_layer_ids),
            output_size=config.hidden_size,
            bias=False,
            params_dtype=vllm_config.model_config.dtype,
            quant_config=self.quant_config,
            prefix=maybe_prefix(prefix, "fc"),
            return_bias=False,
        )
        self.hidden_norm = MuseSparkRMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            has_weight=config.norm_affine,
            zero_centered_gamma=config.norm_zero_centered_gamma,
        )
        self.layers = nn.ModuleList(
            MuseSparkDSparkDecoderLayer(
                draft_config,
                prefix=maybe_prefix(prefix, f"layers.{layer_idx + start_layer_id}"),
            )
            for layer_idx in range(config.num_hidden_layers)
        )
        self.norm = MuseSparkRMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            has_weight=config.norm_affine,
            zero_centered_gamma=config.norm_zero_centered_gamma,
        )
        head_quantization = vllm_config.speculative_config.draft_lm_head_quantization
        self.markov_head = DSparkMarkovHead(
            config.vocab_size,
            config.draft_vocab_size,
            config.markov_rank,
            prefix=maybe_prefix(prefix, "markov_head"),
            quant_config=self.quant_config,
            # The Markov head is a second vocabulary head; quantize it like the
            # lm_head.
            quant_method=(
                None
                if head_quantization is None
                else lm_head_quant_method(head_quantization)
            ),
        )
        self.confidence_head: DSparkConfidenceHead | None = None
        if config.enable_confidence_head:
            confidence_width = config.hidden_size + (
                config.markov_rank if config.confidence_head_with_markov else 0
            )
            self.confidence_head = DSparkConfidenceHead(
                confidence_width,
                prefix=maybe_prefix(prefix, "confidence_head"),
                bias=True,
                with_markov=config.confidence_head_with_markov,
            )

    def _build_fused_kv_buffers(self) -> None:
        layers_attn = [layer.self_attn for layer in self.layers]
        attn0 = layers_attn[0]
        self._context_pre_norms = tuple(attn.pre_qkv_proj_norm for attn in layers_attn)
        kv = [
            _weight_rows(attn.qkv_proj, attn.q_size, attn.q_size + 2 * attn.kv_size)
            for attn in layers_attn
        ]
        refill_derived(self, "_stacked_kv_weight", torch.stack(kv, dim=0))
        self._num_attn_layers = len(layers_attn)
        self._kv_size = attn0.kv_size
        self._head_dim = attn0.head_dim
        self._num_kv_heads = attn0.num_kv_heads
        self._k_norm = attn0.qk_norm
        self._rotary_emb = attn0.rotary_emb
        self._attn_layers = [attn.attn for attn in layers_attn]
        for attn in layers_attn[1:]:
            if (
                attn.kv_size != self._kv_size
                or attn.head_dim != self._head_dim
                or attn.num_kv_heads != self._num_kv_heads
                or attn.qk_norm.variance_epsilon != self._k_norm.variance_epsilon
            ):
                raise ValueError("Muse Spark DSpark layers must share KV geometry")

    def context_kv_modules(self) -> list[nn.Module]:
        return [self.fc, self.hidden_norm, *self._context_pre_norms, *self._attn_layers]

    def _project_muse_context_kv(self, context_states: torch.Tensor) -> torch.Tensor:
        """Apply the two trained Muse input norms, then each layer's K/V map."""
        fc_output = self.hidden_norm(context_states)
        # The pre-norms write into one buffer.
        norms = self._context_pre_norms
        per_layer_context = fc_output.new_empty((len(norms), *fc_output.shape))
        for norm, out in zip(norms, per_layer_context):
            fused_rmsnorm_fwd(
                fc_output,
                norm.weight if norm.has_weight else None,
                norm.variance_epsilon,
                gain_center=norm.fused_gain_center,
                input_scale=norm.applies_weight_before_norm and norm.has_weight,
                out=out,
            )
        return torch.bmm(per_layer_context, self._stacked_kv_weight.transpose(1, 2))

    def precompute_and_store_context_kv(
        self,
        context_states: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mapping: torch.Tensor | list[torch.Tensor | None] | None = None,
    ) -> None:
        num_ctx = context_states.shape[0]
        num_layers = self._num_attn_layers
        all_kv_flat = self._project_muse_context_kv(context_states)
        all_kv = (
            all_kv_flat.view(
                num_layers,
                num_ctx,
                2,
                self._num_kv_heads,
                self._head_dim,
            )
            .permute(2, 0, 1, 3, 4)
            .contiguous()
        )
        all_k = all_kv[0]
        all_v = all_kv[1]
        all_k = self._k_norm(all_k)
        all_k_flat = all_k.view(
            num_layers * num_ctx, self._num_kv_heads, self._head_dim
        )
        if self._rotary_emb is not None:
            positions = context_positions.repeat(num_layers)
            # With the RoPE custom op disabled, calling the module dispatches to
            # forward_native, which replaces the FP32 table (shared with draft
            # layer 0) with a BF16 copy.
            all_k_flat, _ = self._rotary_emb.forward_cuda(
                positions,
                all_k_flat,
                # CUDA RoPE updates both operands in place. Aliasing the same
                # context-key tensor as Q and K rotates it twice.
                None,
            )
        if context_slot_mapping is None:
            return
        all_k = all_k_flat.view(num_layers, num_ctx, self._num_kv_heads, self._head_dim)
        per_layer = isinstance(context_slot_mapping, (list, tuple))
        for layer_idx, attn in enumerate(self._attn_layers):
            slot_mapping = (
                context_slot_mapping[layer_idx] if per_layer else context_slot_mapping
            )
            if slot_mapping is None:
                continue
            attn.impl.do_kv_cache_update(
                attn,
                all_k[layer_idx],
                all_v[layer_idx],
                attn.kv_cache,
                slot_mapping,
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden_states = (
            self.embed_input_ids(input_ids) if input_embeds is None else input_embeds
        )
        x = hidden_states.to(self.config.residual_dtype)
        for layer in self.layers:
            x = layer(positions, x)
        # The final norm joins the last layer's boundary.
        return norm_residual_then_norm(x, self.norm, out_dtype=self.default_dtype)[0]


class MuseSparkDSparkForCausalLM(Qwen3DSparkForCausalLM, SupportsCombineOnTarget):
    """Muse DSpark head with the target's output-distribution transform."""

    has_own_lm_head = True
    # Builds its lm_head with speculative_config.draft_lm_head_quantization.
    quantizes_own_lm_head = True

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_stacked={
            ".self_attn.q_proj.": (".self_attn.qkv_proj.", "q"),
            ".self_attn.k_proj.": (".self_attn.qkv_proj.", "k"),
            ".self_attn.v_proj.": (".self_attn.qkv_proj.", "v"),
            ".self_attn.o_gate_proj.": (".self_attn.qkv_proj.", "o_gate"),
            ".feed_forward.gate_proj.": (".feed_forward.gate_up_proj.", 0),
            ".feed_forward.up_proj.": (".feed_forward.gate_up_proj.", 1),
        }
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        nn.Module.__init__(self)
        assert vllm_config.speculative_config is not None
        self.vllm_config = vllm_config
        # The draft-layer kernels under --monokernel (ROCm), set after loading.
        self.mono = None
        self.draft_model_config = vllm_config.speculative_config.draft_model_config
        self.config = self.draft_model_config.hf_config
        target_layer_num = vllm_config.model_config.get_total_num_hidden_layers()
        self.model = MuseSparkDSparkModel(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "model"),
            start_layer_id=target_layer_num,
        )
        lm_head_quantization = vllm_config.speculative_config.draft_lm_head_quantization
        self.lm_head = ParallelLMHead(
            self.config.draft_vocab_size,
            self.config.hidden_size,
            padding_size=(
                DEFAULT_VOCAB_PADDING_SIZE
                if lm_head_quantization is None
                else lm_head_padding_size(get_tensor_model_parallel_world_size())
            ),
            prefix=maybe_prefix(prefix, "lm_head"),
            quant_method=(
                None
                if lm_head_quantization is None
                else lm_head_quant_method(lm_head_quantization)
            ),
        )
        self.logits_processor = LogitsProcessor(self.config.draft_vocab_size)
        self.target_vocab_size = vllm_config.model_config.get_vocab_size()
        self.draft_id_to_target_id = nn.Parameter(
            torch.zeros(self.config.draft_vocab_size, dtype=torch.long),
            requires_grad=False,
        )
        metap = self.config.metap
        if metap.use_metap and metap.router_has_one_inf_dim:
            width_mult = self.config.hidden_size / metap.base_width
            if metap.metap_mode == "mup":
                self.output_multiplier = width_mult**-1
            elif metap.metap_mode == "sp":
                self.output_multiplier = width_mult**-0.5
            else:
                raise ValueError(f"Unknown Metap mode {metap.metap_mode!r}")
        else:
            self.output_multiplier = 1.0
        self.output_soft_cap_temp = self.config.output_soft_cap_temp
        # With --monokernel on ROCm, a Markov round of the speculator's
        # sequential sampling is one launch. Batch-sharded sampling keeps its
        # own sharded loop.
        if (
            vllm_config.kernel_config.monokernel
            and not vllm_config.parallel_config.enable_batch_sharded_sampling
        ):
            self.sample_sequential = fused_markov.sample_sequential  # type: ignore[assignment]
        if use_fused_markov_sampling(vllm_config):
            # With --monokernel, these launches draft only on vocabulary shards;
            # otherwise the monokernel's Markov hook drafts.
            fused = MuseSparkFusedMarkov(
                self, fallback=getattr(self, "sample_sequential", None)
            )
            self.sample_sequential = fused.sample  # type: ignore[assignment]
            if vllm_config.kernel_config.monokernel:
                # Steps of 1-2 requests take the lm_head and the Markov steps
                # as one launch.
                self.fused_draft_head = MuseSparkFusedDraftHead(self, fused)
                self.sample_sequential = self.fused_draft_head.sample  # type: ignore[assignment]

    def forward(  # type: ignore[override]
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Ahead of the draft model's compiled __call__: the kernels or stock.
        if self.mono is not None:
            out = self.mono.try_forward(self.model, input_ids, positions, inputs_embeds)
            if out is not None:
                return out
        return super().forward(input_ids, positions, inputs_embeds)

    def apply_output_logit_transform(self, logits: torch.Tensor) -> torch.Tensor:
        logits = logits.float() * self.output_multiplier
        if self.output_soft_cap_temp is not None:
            logits = self.output_soft_cap_temp * torch.tanh(
                logits / self.output_soft_cap_temp
            )
        return logits

    def compute_draft_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Identical full-vocabulary heads may be shared with an FP32 target head.
        return self.logits_processor(
            self.lm_head, hidden_states.to(self.lm_head.params_dtype)
        )

    def compute_draft_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """This TP rank's vocabulary shard of compute_draft_logits, not
        gathered."""
        return self.logits_processor(
            self.lm_head, hidden_states.to(self.lm_head.params_dtype), skip_gather=True
        )

    def combine_hidden_states(
        self, hidden_states: torch.Tensor, rows_replicated: bool = True
    ) -> torch.Tensor:
        """Apply the fc to the concatenated aux states. `rows_replicated`: every TP
        rank holds the same rows."""
        # Target residuals are FP32; the training collator casts features before FC.
        hidden_states = hidden_states.to(self.model.fc.params_dtype)
        fc_columns = getattr(self, "_fc_columns", None)
        if (
            rows_replicated
            and fc_columns is not None
            and hidden_states.dim() == 2
            and hidden_states.shape[0] <= FC_COLUMN_SHARD_MAX_ROWS
        ):
            # Every TP rank holds the same (gathered) target rows: compute this
            # rank's output columns and all-gather them, so each rank reads 1/tp
            # of the weight.
            out = dispatch_unquantized_gemm()(self.model.fc, hidden_states, fc_columns)
            return tensor_model_parallel_all_gather(out, dim=-1)
        return super().combine_hidden_states(hidden_states)

    def _bind_fc_columns(self) -> None:
        """This rank's output rows of the replicated (BF16) fc weight, as a view;
        None: the fc runs whole."""
        self._fc_columns: torch.Tensor | None = None
        fc = self.model.fc
        tp = get_tensor_model_parallel_world_size()
        if (
            tp == 1
            or not isinstance(fc.quant_method, UnquantizedLinearMethod)
            or fc.output_size % tp
        ):
            return
        cols = fc.output_size // tp
        start = get_tensor_model_parallel_rank() * cols
        self._fc_columns = fc.weight[start : start + cols]
        logger.info_once(
            "Muse Spark DSpark draft: fc on output columns [%d, %d) of each rank "
            "for up to %d replicated rows, then an all-gather.",
            start,
            start + cols,
            FC_COLUMN_SHARD_MAX_ROWS,
            scope="local",
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        model_weights = {}
        for name, loaded_weight in weights:
            if name == "t2d":
                continue
            if name == "d2t":
                name = "draft_id_to_target_id"
            elif "lm_head" not in name:
                name = "model." + name
            model_weights[name] = loaded_weight
        mapper = WeightsMapper(
            orig_to_new_substr={
                "model.embed_tokens": None,
                "model.mask_embedding": None,
            },
            orig_to_new_stacked=self.hf_to_vllm_mapper.orig_to_new_stacked,
        )
        return AutoWeightsLoader(self).load_weights(
            model_weights.items(), mapper=mapper
        )

    def process_weights_after_loading(self) -> None:
        super().process_weights_after_loading()
        materialize_residual_path_constants(self.model)
        self._bind_fc_columns()
        maybe_attach_drafter(self)
        if (head := getattr(self, "fused_draft_head", None)) is not None:
            head.prepare()
        if hasattr(self, "sample_sequential"):
            # The fused rounds sample in draft ids, so they need d2t = 0.
            self.d2t_is_identity = not self.draft_id_to_target_id.any().item()
