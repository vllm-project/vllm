# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only ZAYA1 model (AR, and single- and double-forward drafting)."""

import importlib.util
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from transformers.models.zaya.configuration_zaya import ZayaConfig

from vllm.compilation.decorators import support_torch_compile
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.mamba_utils import (
    get_positional_copy_spec,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.interfaces import HasInnerState, IsHybrid
from vllm.model_executor.models.utils import maybe_prefix
from vllm.model_executor.warmup.cutedsl_warmup import (
    register_cutedsl_warmup_provider,
)
from vllm.models.model import Model
from vllm.platforms import current_platform

from .attention import ZayaAttention
from .canvas import (
    ZayaCanvas,
    ZayaSingleForwardHead,
    _Fp8Rows,
    _stage_canvas_decode,
    canvas_padding_mask,
)
from .cca import _cca_state_dtypes, _cca_state_shapes
from .megamoe import MEGAMOE_LOCALIZE_WEIGHTS
from .mixed_graphs import ZayaMixedGraphs
from .moe import ZayaSparseMoeBlock
from .norm import ZayaNormProj, ZayaResidualScaling, gfx950_decode_fusions
from .router_fold import ZayaRouterFold
from .single_forward_attention import (
    _ensure_trtllm_buffers,
    _joint_pass,
    _JointFA4Warmup,
    _resolve_trtllm_bf16_config,
)

if TYPE_CHECKING:
    from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata
    from vllm.v1.attention.backends.short_conv_attn import (
        ShortConvAttentionMetadata,
    )
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.worker.gpu.block_table import BlockTables
    from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
    from vllm.v1.worker.gpu.states import RequestState
    from vllm.v1.worker.utils import AttentionGroup

logger = init_logger(__name__)

_SINGLE_FORWARD_PDL = (
    current_platform.is_cuda() and current_platform.has_device_capability(90)
)
_HAS_CUTEDSL: bool | None = None


def _has_cutedsl() -> bool:
    global _HAS_CUTEDSL
    if _HAS_CUTEDSL is None:
        try:
            _HAS_CUTEDSL = importlib.util.find_spec("cutlass.cute") is not None
        except ModuleNotFoundError:
            _HAS_CUTEDSL = False
    return _HAS_CUTEDSL


_HAS_CUTEDSL_PREP = (
    current_platform.is_cuda()
    and current_platform.has_device_capability(100)
    and _has_cutedsl()
)


class ZayaDecoderLayer(nn.Module):
    def __init__(
        self,
        config: ZayaConfig,
        layer_idx: int,
        quant_config: QuantizationConfig | None,
        prefix: str,
        router_fold: bool = False,
    ):
        super().__init__()
        size = config.hidden_size
        self.input_layernorm = RMSNorm(size, eps=config.rms_norm_eps)
        self.self_attn = ZayaAttention(
            config, layer_idx, quant_config, f"{prefix}.self_attn"
        )
        self.post_attention_residual_scale = ZayaResidualScaling(size)
        self.post_attention_layernorm = RMSNorm(size, eps=config.rms_norm_eps)
        self.mlp = ZayaSparseMoeBlock(config, layer_idx, quant_config, f"{prefix}.mlp")
        self.post_mlp_residual_scale = ZayaResidualScaling(size)
        self.router_fold: ZayaRouterFold | None = None
        if router_fold and ZayaRouterFold.supported(self, layer_idx):
            self.router_fold = ZayaRouterFold(self)
        # gfx950: norms folded into the GEMVs after them (ZayaNormProj)
        fusions = self.router_fold is None and gfx950_decode_fusions(quant_config)
        self.norm_proj = (
            ZayaNormProj(
                self.input_layernorm,
                self.self_attn.qkv_proj.proj,
                f"{prefix}.norm_proj",
            )
            if fusions
            else None
        )
        mlp = self.mlp
        self.norm_router = (
            ZayaNormProj(
                self.post_attention_layernorm,
                mlp.gate.down_proj,
                f"{prefix}.norm_router",
                store_normed=True,
            )
            if fusions
            and not mlp.quantized_input_rows
            and not mlp.megamoe_layer
            and not mlp.is_sequence_parallel
            else None
        )

    def forward(
        self,
        hidden_states: torch.Tensor | None,
        residual: torch.Tensor,
        residual_scale: ZayaResidualScaling | None,
        positions: torch.Tensor,
        router_states: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns the MoE output and the fp32 residual stream it is yet to be
        added to (by the next layer's `residual_scale`, the post-MLP scaling of
        this one); each sublayer runs in the model dtype."""
        if self.router_fold is not None and residual_scale is not None:
            assert hidden_states is not None
            return self.router_fold(
                hidden_states, residual, residual_scale, positions, router_states
            )
        if residual_scale is not None and self.norm_proj is not None:
            assert hidden_states is not None
            proj, residual = self.norm_proj(hidden_states, residual, residual_scale)
            attn = self.self_attn
            hidden_states = attn.o_proj(attn.attend(proj, positions))
        else:
            if residual_scale is None:
                normed = self.input_layernorm(
                    residual.to(self.input_layernorm.weight.dtype)
                )
            else:
                assert hidden_states is not None
                normed, residual = residual_scale(
                    hidden_states, residual, self.input_layernorm
                )
            hidden_states = self.self_attn(normed, positions)
        if self.norm_router is not None:
            router_hidden, residual, normed = self.norm_router(
                hidden_states, residual, self.post_attention_residual_scale
            )
            hidden_states, router_states = self.mlp(
                normed, router_states, router_hidden=router_hidden
            )
            return hidden_states, residual, router_states
        fp8_rows = self.mlp.quantized_input_rows
        normed, residual, *quantized = self.post_attention_residual_scale(
            hidden_states,
            residual,
            self.post_attention_layernorm,
            fp8_rows,
            self.mlp.megamoe_layer,
        )
        quantized_hidden_states = quantized if fp8_rows else None
        hidden_states, router_states = self.mlp(
            normed, router_states, quantized_hidden_states=quantized_hidden_states
        )
        return hidden_states, residual, router_states


@support_torch_compile
class ZayaModel(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size
        )
        self.input_hidden_states_scale = nn.Parameter(torch.ones(config.hidden_size))
        self.input_hidden_states_bias = nn.Parameter(torch.zeros(config.hidden_size))
        # The router fold (see ZayaRouterFold) is on by default on Blackwell
        # and with the gfx950 decode fusions, where it is tuned;
        # additional_config {"zaya_router_fold": false|true} overrides it
        additional_config = vllm_config.additional_config
        if not isinstance(additional_config, dict):
            additional_config = {}
        router_fold = bool(
            additional_config.get(
                "zaya_router_fold",
                (
                    current_platform.is_cuda()
                    and current_platform.is_device_capability_family(100)
                )
                or gfx950_decode_fusions(vllm_config.quant_config),
            )
        )
        self.layers = nn.ModuleList(
            ZayaDecoderLayer(
                config,
                i,
                vllm_config.quant_config,
                f"{prefix}.layers.{i}",
                router_fold=router_fold,
            )
            for i in range(config.num_hidden_layers)
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        hidden_states = (inputs_embeds + self.input_hidden_states_bias) * (
            self.input_hidden_states_scale
        )
        residual = hidden_states.to(torch.float32)
        hidden_states = residual_scale = router_states = None
        for layer in self.layers:
            hidden_states, residual, router_states = layer(
                hidden_states, residual, residual_scale, positions, router_states
            )
            residual_scale = layer.post_mlp_residual_scale
        assert residual_scale is not None and hidden_states is not None
        return residual_scale(hidden_states, residual, self.norm)[0]


class ZayaForCausalLM(Model, HasInnerState, IsHybrid):
    packed_modules_mapping = {
        "qkv_proj.proj": [
            "qkv_proj.q_proj",
            "qkv_proj.k_proj",
            "qkv_proj.v_proj_current",
            "qkv_proj.v_proj_delayed",
        ]
    }

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config: VllmConfig):
        return _cca_state_shapes(vllm_config)

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config: VllmConfig):
        return _cca_state_dtypes(vllm_config)

    @classmethod
    def get_mamba_state_copy_func(cls):
        # The state is indexed by position: a slot holds every speculative
        # token's entry, so it is copied whole, not from the accepted token's slot
        return (get_positional_copy_spec, get_positional_copy_spec)

    # Verify requests of the coming real step, for the draft-head prefetch.
    _num_verify_reqs = 0

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        spec_config = vllm_config.speculative_config
        self.single_forward = spec_config is not None and spec_config.method in (
            "single_forward",
            "double_forward",
        )
        # Set by the speculator; `compute_logits` calls it.
        self.start_sf_draft_prefetch: Callable[[int], None] | None = None
        if vllm_config.num_speculative_tokens and not self.single_forward:
            raise NotImplementedError(
                "ZAYA1 supports only the single_forward and double_forward "
                "speculative methods."
            )
        self.config = config
        self.model = ZayaModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        # FULL graphs of mixed steps, captured by `capture_inner_cudagraphs`
        self.mixed_graphs: ZayaMixedGraphs | None = None
        if self.single_forward:
            self._init_single_forward(vllm_config)
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        if config.tie_word_embeddings:
            self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)
        self.logits_processor = LogitsProcessor(config.vocab_size)
        # additional_config "zaya_fp8_lm_head" (default false): the sampled and
        # verified logits from an FP8 copy of lm_head, quantized as the FP8
        # draft heads are (one scale per vocabulary row, dynamic per-token
        # activations). Faster decode, but the target distribution changes
        # slightly, so outputs no longer match BF16.
        extra = vllm_config.additional_config
        extra = extra if isinstance(extra, dict) else {}
        self.fp8_lm_head = bool(extra.get("zaya_fp8_lm_head", False))
        if self.fp8_lm_head and vllm_config.parallel_config.tensor_parallel_size != 1:
            raise ValueError("zaya_fp8_lm_head needs tensor_parallel_size=1")
        # A 1-tuple, not a submodule: derived state that is never loaded
        self._fp8_lm_head: tuple[_Fp8Rows] | None = None

    def _init_single_forward(self, vllm_config: VllmConfig) -> None:
        """Drafting from a mask canvas after each request's rows (single_forward)
        or run alone after verification (double_forward, `double_forward_draft`),
        whose final hidden states the speculator projects into drafts."""
        spec_config = vllm_config.speculative_config
        assert spec_config is not None
        options = spec_config.speculator_options or {}
        # The verify logits come from lm_head, so FP8 draft heads can change
        # only the acceptance length
        quantization = spec_config.draft_lm_head_quantization
        self.fp8_draft_heads = quantization is not None
        if self.fp8_draft_heads and str(quantization) != "fp8_per_channel_static":
            raise ValueError(
                f"{spec_config.method} supports draft_lm_head_quantization='fp8' "
                f"(fp8_per_channel) only, not {quantization}"
            )
        self.double_forward = spec_config.method == "double_forward"
        self.vllm_config = vllm_config
        single_forward = self.config.single_forward
        rows = single_forward["block_size"]
        if vllm_config.num_speculative_tokens >= rows:
            raise ValueError(
                f"{spec_config.method} drafts at most {rows - 1} tokens per step"
            )
        # Double-forward drafting: mask rows of the draft forward's canvas. The
        # drafts read only the first num_speculative_tokens of them, so fewer
        # rows than the block cost less, though the canvas attends
        # bidirectionally, so the drafts (not the outputs) change with it.
        self.draft_canvas_rows = int(options.get("draft_canvas_rows", rows))
        if not (vllm_config.num_speculative_tokens <= self.draft_canvas_rows <= rows):
            raise ValueError(
                "draft_canvas_rows must lie in "
                f"[num_speculative_tokens, {rows}], got {self.draft_canvas_rows}"
            )
        # Whether this step ran no canvas, so drafts need a forward of their
        # own; set by eager and piecewise steps, read and reset by the speculator
        self.canvas_skipped = False
        self.single_forward_head = ZayaSingleForwardHead(self.config)
        self.canvas = ZayaCanvas(
            rows,
            single_forward["mask_token_id"],
            vllm_config.model_config.max_model_len,
            vllm_config.scheduler_config.max_num_seqs,
        )
        # additional_config, both default true (`_joint_fa4_path`): below
        # _SPLIT_MIN_REQS requests, "zaya_fa4_split_policy" lets the joint pass
        # take up to _JOINT_MAX_SPLITS KV splits per request (off: FA4's own
        # choice, the call from before), and "zaya_fa4_plan_once" builds FA4's
        # plan for them once per forward instead of once per layer
        extra = vllm_config.additional_config
        extra = extra if isinstance(extra, dict) else {}
        self.canvas.fa4_plan_once = bool(extra.get("zaya_fa4_plan_once", True))
        self.canvas.fa4_split_policy = bool(extra.get("zaya_fa4_split_policy", True))
        (
            self.canvas.trtllm_bf16,
            self.canvas.trtllm_bf16_max_reqs,
        ) = _resolve_trtllm_bf16_config(extra)
        if self.canvas.trtllm_bf16:
            logger.info_once(
                "ZAYA: FlashInfer trtllm-gen joint decode pass on for BF16 KV "
                "(up to %d requests)",
                self.canvas.trtllm_bf16_max_reqs,
            )
        for layer in self.model.layers:
            layer.self_attn.set_canvas(self.canvas)
        max_reqs = vllm_config.scheduler_config.max_num_seqs
        max_tokens = (
            max(
                vllm_config.scheduler_config.max_num_batched_tokens,
                vllm_config.compilation_config.max_cudagraph_capture_size or 0,
            )
            + max_reqs * rows
        )
        self.max_canvas_tokens = max_reqs * rows
        self.max_draft_tokens = max_reqs * (self.draft_canvas_rows + 1)
        dtype = vllm_config.model_config.dtype
        buffers = {
            # Read by the speculator, by batch row
            "canvas_hidden": torch.zeros(
                max_reqs, rows, self.config.hidden_size, dtype=dtype
            ),
            "canvas_anchor_positions": torch.zeros(max_reqs, dtype=torch.int64),
            "_canvas_offsets": torch.arange(1, rows + 1),
            "_canvas_query_start_loc": torch.arange(
                0, (max_reqs + 1) * rows, rows, dtype=torch.int32
            ),
            # Double-forward drafts: [newest token, canvas] per request
            "_draft_offsets": torch.arange(rows + 1),
            "_draft_query_start_loc": torch.arange(
                0,
                (max_reqs + 1) * (self.draft_canvas_rows + 1),
                self.draft_canvas_rows + 1,
                dtype=torch.int32,
            ),
            "_draft_state_indices": torch.zeros(max_reqs, dtype=torch.int32),
            "_draft_context_lens": torch.zeros(max_reqs, dtype=torch.int32),
            # Graphs replay on fixed input addresses
            "_canvas_input_ids": torch.zeros(max_tokens, dtype=torch.int32),
            "_canvas_positions": torch.zeros(max_tokens, dtype=torch.int64),
            "_canvas_is_padding": torch.zeros(max_tokens, dtype=torch.bool),
        }
        for name, tensor in buffers.items():
            self.register_buffer(name, tensor, persistent=False)
        # Pre-allocate trtllm-gen workspace and multi-CTA counter before KV-cache
        # memory profiling and CUDA graph capture.
        if self.canvas.trtllm_bf16 and self.canvas_hidden.is_cuda:
            max_packed = max_reqs * (vllm_config.num_speculative_tokens + 1 + rows)
            _ensure_trtllm_buffers(
                self.canvas_hidden.device,
                max_packed,
                self.config.num_attention_heads,
            )
        # Compiles the joint pass's FA4 kernels before serving
        self._joint_fa4_warmup = _JointFA4Warmup(self)
        register_cutedsl_warmup_provider(self._joint_fa4_warmup)
        self._draft_block_table: torch.Tensor | None = None
        # Decode-only staging (`_stage_canvas_decode`): context lengths, packed
        # rows, packed sources, packed canvas starts, packed query start locs
        self._canvas_stage_buffers: tuple[torch.Tensor, ...] | None = None
        if not self.double_forward:
            self.mixed_graphs = ZayaMixedGraphs(self, vllm_config)

    def _stage_canvas(
        self, input_ids: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Append each request's canvas rows to the scheduled rows."""
        canvas = self.canvas
        attn_metadata = get_forward_context().attn_metadata
        layer = self.model.layers[0].self_attn
        cca: ShortConvAttentionMetadata | None = None
        attn: FlashAttentionMetadata | None = None
        if isinstance(attn_metadata, dict):
            cca = attn_metadata.get(layer.qkv_proj.prefix)  # ty: ignore[invalid-assignment]
            attn = attn_metadata.get(layer.attn.layer_name)  # ty: ignore[invalid-assignment]
        canvas.active = cca is not None and attn is not None
        if attn_metadata is None:
            # Profile run: size activations and workspaces for the largest
            # forward, the scheduled rows with full canvases or (double-forward)
            # the larger of the scheduled rows and a draft forward
            num_tokens = input_ids.shape[0]
            if self.double_forward:
                total = max(num_tokens, self.max_draft_tokens)
            else:
                total = num_tokens + self.max_canvas_tokens
            total = min(total, self._canvas_input_ids.numel())
            self._canvas_input_ids[num_tokens:total] = canvas.mask_token_id
            self._canvas_input_ids[:num_tokens] = input_ids
            self._canvas_positions[:total] = 0
            return self._canvas_input_ids[:total], self._canvas_positions[:total]
        if cca is None or attn is None:  # Dummy runs (canvas inactive)
            return input_ids, positions
        runtime_mode = get_forward_context().cudagraph_runtime_mode
        if (
            cca.num_prefills == 0
            and not (self.double_forward or runtime_mode == CUDAGraphMode.PIECEWISE)
            and (
                cca.state_indices_tensor_p is None
                or cca.state_indices_tensor_p.numel() == 0
            )
        ):
            return self._stage_canvas_decode(input_ids, positions, cca, attn)
        num_decodes = cca.num_decodes
        num_reqs = num_decodes + cca.num_prefills
        num_tokens = input_ids.shape[0]
        # Piecewise graphs are keyed by the scheduled rows alone, so their steps
        # (mixed steps without a FULL graph, `ZayaMixedGraphs`) draft with a
        # forward of their own, as double-forward drafting does
        will_skip = self.double_forward or runtime_mode == CUDAGraphMode.PIECEWISE
        starts = attn.query_start_loc[: num_reqs + 1]
        if self._draft_block_table is None:
            self._draft_block_table = attn.block_table.new_zeros(
                self._draft_state_indices.shape[0], attn.block_table.shape[1]
            )
        state_d = (
            cca.state_indices_tensor_d[:, 0]
            if (num_decodes and cca.state_indices_tensor_d is not None)
            else None
        )
        state_p = cca.state_indices_tensor_p
        if (
            will_skip
            and _HAS_CUTEDSL_PREP
            and num_reqs > 0
            and positions.is_cuda
            and positions.dtype == torch.int64
            and positions.stride(0) == 1
            and starts.dtype == torch.int32
            and starts.stride(0) == 1
            and attn.block_table.dtype == torch.int32
            and attn.block_table.stride(1) == 1
            and self._draft_block_table.dtype == torch.int32
            and self._draft_block_table.stride(1) == 1
            and (
                num_decodes == 0
                or (state_d is not None and state_d.dtype == torch.int32)
            )
            and (
                num_reqs == num_decodes
                or (state_p is not None and state_p.dtype == torch.int32)
            )
        ):
            from .cutedsl_single_forward_prep import (
                cutedsl_tf_verify_prep,
            )

            cutedsl_tf_verify_prep(
                starts,
                positions,
                state_d,
                state_p,
                attn.block_table[:num_reqs],
                self.canvas_anchor_positions,
                self._draft_state_indices,
                self._draft_block_table,
                num_decodes,
                num_reqs,
                num_tokens,
                use_pdl=_SINGLE_FORWARD_PDL,
            )
            canvas.num_tokens = num_tokens
            canvas.num_reqs = num_reqs
            canvas.anchor_positions = self.canvas_anchor_positions[:num_reqs]
            canvas.context_lens = None
            canvas.state_indices = self._draft_state_indices[:num_reqs]
            canvas.query_start_loc = self._canvas_query_start_loc[: num_reqs + 1]
            canvas.block_table = attn.block_table[:num_reqs]
            self.canvas_skipped = True
            canvas.active = False
            return input_ids, positions
        # The anchor: a decode's first row, a prefill chunk's last row
        anchor_rows = torch.cat([starts[:num_decodes], starts[num_decodes + 1 :] - 1])
        anchors = positions[anchor_rows.clamp(0, num_tokens - 1)]
        slots = [state_p]
        if num_decodes:
            slots.insert(0, state_d)
        canvas.num_tokens = num_tokens
        canvas.num_reqs = num_reqs
        canvas.anchor_positions = anchors
        canvas.context_lens = (anchors + 1).to(torch.int32)
        canvas.state_indices = torch.cat([x for x in slots if x is not None])
        canvas.query_start_loc = self._canvas_query_start_loc[: num_reqs + 1]
        canvas.block_table = attn.block_table[:num_reqs]
        self.canvas_anchor_positions[:num_reqs] = anchors
        # Kept for double_forward_draft, in buffers that graph replays update
        self._draft_state_indices[:num_reqs] = canvas.state_indices
        self._draft_block_table[:num_reqs] = canvas.block_table
        self.canvas_skipped = will_skip
        if self.canvas_skipped:
            canvas.active = False
            return input_ids, positions
        canvas.packed_rows = None
        canvas.joint = canvas.pack_queries = False
        if cca.num_prefills == 0:
            self._pack_canvas(starts, num_tokens, attn.max_query_len)
        total = num_tokens + num_reqs * canvas.rows
        ids = self._canvas_input_ids[:total]
        ids[:num_tokens] = input_ids
        ids[num_tokens:] = canvas.mask_token_id
        pos = self._canvas_positions[:total]
        pos[:num_tokens] = positions
        pos[num_tokens:].view(num_reqs, canvas.rows)[:] = (
            anchors[:, None] + self._canvas_offsets
        )
        return ids, pos

    def _stage_canvas_decode(
        self, input_ids: torch.Tensor, positions: torch.Tensor, cca, attn
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`_stage_canvas` and `_pack_canvas` of a decode-only step with the
        canvas, in one launch instead of about 29 small torch ops."""
        canvas = self.canvas
        num_reqs, rows = cca.num_decodes, canvas.rows
        if self._draft_block_table is None:
            self._draft_block_table = attn.block_table.new_zeros(
                self._draft_state_indices.shape[0], attn.block_table.shape[1]
            )
        if self._canvas_stage_buffers is None:
            device = input_ids.device
            max_reqs = self._draft_state_indices.shape[0]
            max_tokens = self._canvas_input_ids.numel()
            self._canvas_stage_buffers = (
                torch.empty(max_reqs, dtype=torch.int32, device=device),
                torch.empty(max_tokens, dtype=torch.int64, device=device),
                torch.empty(max_tokens, dtype=torch.int64, device=device),
                torch.empty(max_reqs, dtype=torch.int64, device=device),
                torch.empty(max_reqs + 1, dtype=torch.int32, device=device),
            )
        context_lens, packed, sources, canvas_start, pqsl = self._canvas_stage_buffers
        query_start_loc = attn.query_start_loc[: num_reqs + 1]
        block_table = attn.block_table[:num_reqs]
        total = input_ids.shape[0] + num_reqs * rows
        context = get_forward_context()
        is_padding = context.is_padding
        fuse_padding = (
            is_padding is not None
            and is_padding.shape[0] == input_ids.shape[0]
            and is_padding.shape[0] < total
            and is_padding.is_contiguous()
        )
        (
            ids,
            pos,
            anchors,
            context_lens,
            state_indices,
            packed,
            sources,
            canvas_start,
            pqsl,
        ) = _stage_canvas_decode(
            input_ids,
            positions,
            query_start_loc,
            cca.state_indices_tensor_d[:, 0],
            block_table,
            self._draft_block_table,
            (
                self._canvas_input_ids,
                self._canvas_positions,
                self.canvas_anchor_positions,
                context_lens,
                self._draft_state_indices,
                packed,
                sources,
                canvas_start,
                pqsl,
            ),
            rows,
            canvas.mask_token_id,
            is_padding_in=is_padding if fuse_padding else None,
            is_padding_out=self._canvas_is_padding if fuse_padding else None,
        )
        if fuse_padding:
            context.is_padding = self._canvas_is_padding[:total]
        self.canvas_skipped = False
        canvas.num_tokens = input_ids.shape[0]
        canvas.num_reqs = num_reqs
        canvas.anchor_positions = anchors
        canvas.context_lens = context_lens
        canvas.state_indices = state_indices
        canvas.query_start_loc = self._canvas_query_start_loc[: num_reqs + 1]
        canvas.block_table = block_table
        canvas.packed_rows = packed
        canvas.packed_sources = sources
        canvas.packed_canvas_start = canvas_start
        canvas.scheduled_query_start_loc = query_start_loc
        canvas.joint = _joint_pass(self.model.layers[0].self_attn.attn)
        canvas.pack_queries = canvas.joint
        canvas.packed_query_start_loc = pqsl
        canvas.max_packed_rows = attn.max_query_len + rows
        canvas.fa4_args = None  # built by the first layer's joint pass
        return ids, pos

    def _pack_canvas(
        self, query_start_loc: torch.Tensor, num_tokens: int, max_query_len: int
    ) -> None:
        """Order rows by request, each request's canvas then its scheduled rows."""
        canvas = self.canvas
        num_reqs, rows = canvas.num_reqs, canvas.rows
        device = query_start_loc.device
        row = torch.arange(num_tokens, device=device, dtype=query_start_loc.dtype)
        request = torch.searchsorted(query_start_loc[1:], row, right=True)
        packed_starts = query_start_loc + rows * torch.arange(
            num_reqs + 1, device=device
        )
        canvas_start = packed_starts[:-1]
        canvas_rows = canvas_start[:, None] + self._draft_offsets[:rows]
        # Padding rows after the last request keep their places after the canvases
        canvases_before = (request + 1).clamp(max=num_reqs)
        packed = torch.cat([row + rows * canvases_before, canvas_rows.flatten()])
        sources = torch.empty_like(packed)
        sources[packed] = torch.arange(packed.shape[0], device=device)
        canvas.packed_rows = packed
        canvas.packed_sources = sources
        canvas.packed_canvas_start = canvas_start
        canvas.scheduled_query_start_loc = query_start_loc
        canvas.joint = _joint_pass(self.model.layers[0].self_attn.attn)
        canvas.pack_queries = canvas.joint
        canvas.packed_query_start_loc = packed_starts.to(torch.int32)
        canvas.max_packed_rows = max_query_len + rows
        canvas.fa4_args = None  # built by the first layer's joint pass

    def double_forward_draft(
        self,
        token_ids: torch.Tensor,
        positions: torch.Tensor,
        num_accepted: torch.Tensor,
        *,
        pre_staged: bool = False,
    ) -> torch.Tensor:
        """Double-forward drafting: run each request's newest token, not yet in the
        cache, and a canvas after it, against the cache and CCA state the last
        verification left (`num_accepted` tokens of it accepted). Changes neither.

        Returns the final hidden states of the newest token's row (causal, so
        the target head on it gives the next token's target distribution) and
        the canvas rows after it, `[num_reqs, 1 + rows, hidden]`.
        """
        from vllm.forward_context import set_forward_context

        canvas = self.canvas
        num_reqs = token_ids.shape[0]
        rows = self.draft_canvas_rows + 1
        total = num_reqs * rows
        if pre_staged:
            ids_flat = self._canvas_input_ids[:total]
            pos_flat = self._canvas_positions[:total]
            context_lens = self._draft_context_lens[:num_reqs]
        else:
            ids = self._canvas_input_ids[:total].view(num_reqs, rows)
            ids[:, 0] = token_ids
            ids[:, 1:] = canvas.mask_token_id
            pos = self._canvas_positions[:total].view(num_reqs, rows)
            pos[:] = positions[:, None] + self._draft_offsets[:rows]
            ids_flat = ids.flatten()
            pos_flat = pos.flatten()
            context_lens = positions.to(torch.int32)
        canvas.active = True
        canvas.num_tokens = 0
        canvas.packed_rows = None
        canvas.joint = canvas.pack_queries = False
        canvas.num_reqs = num_reqs
        canvas.segment_rows = rows
        canvas.leading_token = True
        canvas.num_accepted = num_accepted
        canvas.state_indices = self._draft_state_indices[:num_reqs]
        canvas.query_start_loc = self._draft_query_start_loc[: num_reqs + 1]
        canvas.block_table = self._draft_block_table[:num_reqs]  # type: ignore[index]
        canvas.context_lens = context_lens
        try:
            with set_forward_context(None, self.vllm_config):
                hidden_states = self.model(ids_flat, pos_flat)
        finally:
            canvas.active = False
            canvas.segment_rows = canvas.rows
            canvas.leading_token = False
            canvas.num_accepted = None
        return hidden_states.view(num_reqs, rows, -1)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors=None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if not self.single_forward:
            return self.model(input_ids, positions, inputs_embeds)
        assert input_ids is not None and inputs_embeds is None
        if self.mixed_graphs is not None:
            hidden_states = self.mixed_graphs.replay(input_ids, positions)
            if hidden_states is not None:
                return hidden_states
        num_tokens = input_ids.shape[0]
        input_ids, positions = self._stage_canvas(input_ids, positions)
        context = get_forward_context()
        context.is_padding = canvas_padding_mask(
            context.is_padding, self._canvas_is_padding, input_ids.shape[0]
        )
        hidden_states = self.model(input_ids, positions)
        canvas = self.canvas
        if canvas.active:
            canvas.active = False
            self.canvas_hidden[: canvas.num_reqs] = hidden_states[num_tokens:].view(
                canvas.num_reqs, canvas.rows, -1
            )
        return hidden_states[:num_tokens]

    def prepare_inputs(
        self,
        input_batch: "InputBatch",
        req_states: "RequestState",
        scheduled_encoder_inputs: dict[str, list[int]] | None,
    ) -> dict[str, Any]:
        # Real steps only: the runner's sampling call then starts the prefetch.
        self._num_verify_reqs = (
            input_batch.num_reqs
            if scheduled_encoder_inputs is not None and input_batch.num_draft_tokens
            else 0
        )
        return super().prepare_inputs(input_batch, req_states, scheduled_encoder_inputs)

    def initialize_kv_cache(
        self, kv_cache_config: "KVCacheConfig", block_tables: "BlockTables"
    ) -> None:
        super().initialize_kv_cache(kv_cache_config, block_tables)
        if self.mixed_graphs is not None:
            # Captured against the previous KV cache (e.g. memory profiling's)
            self.mixed_graphs.release()

    def capture_inner_cudagraphs(
        self,
        input_buffers: "InputBuffers",
        block_tables: "BlockTables",
        attn_groups: "list[list[AttentionGroup]]",
        kv_cache_config: "KVCacheConfig",
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        super().capture_inner_cudagraphs(
            input_buffers, block_tables, attn_groups, kv_cache_config, stream
        )
        if self.mixed_graphs is not None:
            self.mixed_graphs.capture(
                self._bound()[0],
                input_buffers,
                block_tables,
                attn_groups,
                kv_cache_config,
                stream,
            )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self._fp8_lm_head is not None:
            # One rank and no logit scale or soft cap, as the logits processor
            logits = self._fp8_lm_head[0](hidden_states)
            logits = logits[..., : self.config.vocab_size]
        else:
            logits = self.logits_processor(self.lm_head, hidden_states)
        # Overlaps the draft head with rejection sampling of the verify logits.
        num_verify, self._num_verify_reqs = self._num_verify_reqs, 0
        if self.start_sf_draft_prefetch is not None and num_verify:
            self.start_sf_draft_prefetch(num_verify)
        return logits

    _SINGLE_FORWARD_WEIGHTS = {
        "diffusion_output_layer.weight": "single_forward_head.output_weight",
        "diffusion_markov_head.w1": "single_forward_head.markov_w1",
        "diffusion_markov_head.w2": "single_forward_head.markov_w2",
    }

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters(remove_duplicate=False))
        params.update(self.named_buffers())
        loaded: set[str] = set()

        def load_expert(name: str, weight: torch.Tensor, shard_id: str) -> None:
            param = params[name]
            for expert_id, expert_weight in enumerate(weight):
                param.weight_loader(
                    param, expert_weight, name, shard_id=shard_id, expert_id=expert_id
                )
            loaded.add(name)

        def load_megamoe(
            layer: str, param_name: str, weight: torch.Tensor, shard_id: str
        ) -> None:
            megamoe = self.get_submodule(f"{layer}.mlp").megamoe
            if megamoe is None:
                return
            if param_name != "weight":
                raise ValueError("ZAYA MegaMoE needs a BF16 expert checkpoint")
            for param in megamoe.load_bf16_experts(weight, shard_id):
                loaded.add(f"{layer}.mlp.megamoe.{param}")

        cca_shards = ("q_proj", "k_proj", "v_proj_current", "v_proj_delayed")
        for name, weight in weights:
            if name.startswith("diffusion_"):
                if self.single_forward:
                    param = params[self._SINGLE_FORWARD_WEIGHTS[name]]
                    param.data.copy_(weight)
                    loaded.add(self._SINGLE_FORWARD_WEIGHTS[name])
                continue  # Draft heads, unused by autoregressive decoding
            module, _, leaf = name.rpartition(".")
            cca, _, shard = module.rpartition(".")
            if cca.endswith(".qkv_proj") and shard in cca_shards:
                param = params[f"{cca}.proj.{leaf}"]
                param.weight_loader(param, weight, cca_shards.index(shard))
                loaded.add(f"{cca}.proj.{leaf}")
                continue
            # Experts are stacked: `experts.{gate_up,down}_proj[.<quant param>]`
            prefix, is_expert, suffix = name.partition(".mlp.experts.")
            proj, _, param_name = suffix.partition(".")
            experts = f"{prefix}.mlp.experts.routed_experts"
            param_name = param_name or "weight"
            if is_expert and proj == "gate_up_proj":
                gate, up = weight.chunk(2, dim=1)
                load_expert(f"{experts}.w13_{param_name}", gate, "w1")
                load_expert(f"{experts}.w13_{param_name}", up, "w3")
                load_megamoe(prefix, param_name, gate, "w1")
                load_megamoe(prefix, param_name, up, "w3")
            elif is_expert and proj == "down_proj":
                load_expert(f"{experts}.w2_{param_name}", weight, "w2")
                load_megamoe(prefix, param_name, weight, "w2")
            elif name != "lm_head.weight" or not self.config.tie_word_embeddings:
                param = params[name]
                loader = getattr(param, "weight_loader", default_weight_loader)
                loader(param, weight)
                loaded.add(name)
        if self.single_forward and self.fp8_draft_heads:
            self.single_forward_head.quantize_fp8()
        if self.fp8_lm_head:
            fresh = _Fp8Rows(self.lm_head.weight.data)
            if self._fp8_lm_head is None:
                self._fp8_lm_head = (fresh,)
            else:  # refreshed in place, so captured graphs keep valid tensors
                old = self._fp8_lm_head[0]
                for dst, src in zip(old.rows, fresh.rows):
                    dst.copy_(src)
                old.weight_scale.copy_(fresh.weight_scale)
            logger.info_once("ZAYA1: FP8 lm_head (zaya_fp8_lm_head)")
        localized = 0
        for layer in self.model.layers:
            if layer.router_fold is not None:
                layer.router_fold.refresh()
            megamoe = getattr(getattr(layer, "mlp", None), "megamoe", None)
            if megamoe is not None:
                if hasattr(megamoe, "finalize_weights"):
                    megamoe.finalize_weights()
                elif MEGAMOE_LOCALIZE_WEIGHTS:
                    localized += megamoe.mega.localize_weights()
        if localized:
            logger.info("ZAYA MegaMoE: %d layers' experts localized", localized)
        return loaded
