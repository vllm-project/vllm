# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Qwen4Exp MTP (Multi-Token Predictor) model.

The MTP draft model reuses the Qwen4Exp backbone (PLE/HC/MoE) but:
  - drops all multi-modal handling (text-only),
  - forces PLE off while keeping the main model's HC stream count,
  - fuses the backbone hidden and the new-token embedding via
    `residual_linear_shared` (fc_embedding + shared fc_hidden) instead of
    the `Linear(2H, H)` + repeat used by other MTP variants,
  - emits TWO hidden streams per step (scheme A): a single stream [T, H]
    (final-mixer collapsed, fed to the LM head) and a pre-final-mixer
    multi stream [T, hc_count*H] (fed to the next draft step).
"""

from collections.abc import Iterable

import regex as re
import torch

from ._mtp_runtime import (
    _Q38_DUMP_DRAFT_H,
    _Q38_LMH_MB,
    _Q38_MTP_NORM,
    _Q38_SPH,
    _q38_dump_draft,
)
from ._mtp_runtime import _q38_dump as _q38_dump
from ._mtp_runtime import _q38_dump_flush as _q38_dump_flush

# Register calibration cleanup before the model dependencies register their own
# exit hooks. Python executes these hooks in reverse registration order.
# isort: split

from torch import nn
from transformers import Qwen4ExpTextConfig

from vllm import envs
from vllm.config import VllmConfig, replace, set_current_vllm_config
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.kernels.triton.fused_pre_fc_norms import fused_pre_fc_norms_split
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import ColumnParallelLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.utils import configure_quant_config
from vllm.model_executor.models.interfaces import SupportsHCSP, SupportsPP
from vllm.model_executor.models.qwen3_5 import Qwen3_5Model
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    get_draft_quant_config,
    get_fused_shared_expert_layers,
    make_empty_intermediate_tensors_factory,
    maybe_fuse_shared_experts,
    maybe_prefix,
)
from vllm.models.common.ops.sequence_parallel import (
    sp_all_gather,
    sp_padding_mask,
    sp_shard,
)
from vllm.sequence import IntermediateTensors

from ..common.hyperconnection import is_hc_sequence_parallel_enabled
from .hyperconnection import GatedResidual, HyperConnectionConfig
from .low_latency_gemm import enable_qwen4_exp_low_latency_gemm
from .model import (
    _EXTRA_WEIGHTS_MAPPER,
    _QWEN4_EXP_IGNORED_MISSING_SUFFIXES,
    Qwen4ExpDecoderLayer,
    Qwen4ExpMixtureOfExperts,
    Qwen4ExpSparseMoeBlock,
    _bind_warm_layers,
    get_qsa_topk_buffer_width,
)


def _q38_find_bf16_head(
    mtp, target
):  # The BF16 lm_head for the sparse draft head
    def ok(t):
        return (
            t is not None
            and isinstance(t, torch.Tensor)
            and t.dtype == torch.bfloat16
            and t.dim() == 2
        )

    if isinstance(target, torch.Tensor):
        if ok(target):
            return target, "tensor argument"
        target = None
    notes = []
    if target is not None:
        from vllm.v1.worker.gpu.spec_decode.eagle.utils import get_target_lm_head

        lang = (
            target.get_language_model()
            if hasattr(target, "get_language_model")
            else target
        )
        head = get_target_lm_head(target, lang)
        w = getattr(head, "weight", None)
        notes.append(
            f"target head {type(head).__name__} weight "
            f"{None if w is None else (w.dtype, tuple(w.shape))}"
        )
        if ok(w):
            return w, "target lm_head (" + notes[-1] + ")"
    own = getattr(mtp.lm_head, "weight", None)
    notes.append(
        f"draft head {type(mtp.lm_head).__name__} weight "
        f"{None if own is None else (own.dtype, tuple(getattr(own, 'shape', ())))}"
    )
    if ok(own):
        return own, "draft lm_head (" + notes[-1] + ")"
    import json
    from pathlib import Path

    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    config = mtp.vllm_config
    model = config.model_config

    def weight_file(name):
        local = Path(model.model)
        if local.is_dir():
            return local / name
        return Path(
            hf_hub_download(
                model.model,
                name,
                revision=model.revision,
                cache_dir=config.load_config.download_dir,
            )
        )

    index = weight_file("model.safetensors.index.json")
    with index.open() as stream:
        shard = json.load(stream)["weight_map"]["lm_head.weight"]
    dev = next(mtp.parameters()).device
    with safe_open(weight_file(shard), "pt", device=str(dev)) as f:
        w = f.get_tensor("lm_head.weight")
        if not ok(w):
            raise ValueError(
                "The sparse MTP head needs unquantized BF16 vocabulary weights"
            )
        w = w.contiguous()
    return w, "checkpoint lm_head.weight (" + "; ".join(notes) + ")"


def _q38_lmh_fork(model):
    plan = getattr(model, "_q38_lmh_plan", None)
    if plan is None:
        import os

        from vllm.q38_l2warm import L2Warm

        head = model.lm_head
        ts = [
            t
            for t in list(head.parameters(recurse=False))
            + list(head.buffers(recurse=False))
            if t is not None and t.is_cuda and t.dim() == 2 and t.is_contiguous()
        ]
        ts = sorted(ts, key=lambda t: t.numel() * t.element_size(), reverse=True)[:2]
        total = sum(t.numel() * t.element_size() for t in ts)
        frac = min(1.0, _Q38_LMH_MB * 1e6 / total) if total else 0.0
        parts = [t[: max(1, int(t.shape[0] * frac))] for t in ts]
        plan = L2Warm(
            parts,
            nprog=int(os.environ.get("Q38_LMH_WARM_PROGS", "64")),
            evict_last=True,
        )
        model._q38_lmh_plan = plan
        print(
            f"q38 draft lm_head warm: {plan.nbytes / 1e6:.1f} MB of "
            f"{total / 1e6:.1f} MB "
            f"({[tuple(t.shape) for t in ts]}, {plan.nprog} CTAs)",
            flush=True,
        )
    from vllm.q38_l2warm import fork_warm

    return fork_warm(plan, key="lmh")


def _q38_norm(norm, x):
    if (
        _Q38_MTP_NORM
        and x.dim() == 2
        and x.shape[0] <= 64
        and x.dtype == torch.bfloat16
        and x.stride(-1) == 1
    ):
        from vllm.q38_gemma_norm import gemma_rms_norm

        return gemma_rms_norm(norm, x)
    return norm(x)


def _remap_ignored_layers(
    ignored_layers: list[str],
    mtp_start_layer_idx: int,
) -> list[str]:
    remapped: list[str] = []
    for name in ignored_layers:
        if name.startswith("mtp."):
            new_name = re.sub(
                r"(?<=\.layers\.)\d+",
                lambda m: str(mtp_start_layer_idx + int(m.group(0))),
                name,
            )
            remapped.append(new_name)
        else:
            remapped.append(name)
    return remapped


def _remap_quantized_layers(
    quantized_layers: dict[str, dict],
    mtp_start_layer_idx: int,
) -> dict[str, dict]:
    """Map checkpoint MTP layer indices to standalone draft indices."""
    return {
        _remap_ignored_layers([name], mtp_start_layer_idx)[0]: layer_info
        for name, layer_info in quantized_layers.items()
    }


def _remap_mtp_weight_name(name: str) -> str | None:
    """Map Qwen4Exp checkpoint paths into the standalone draft model."""
    for checkpoint_prefix in (
        "model.language_model.",
        "language_model.",
    ):
        if name.startswith(checkpoint_prefix):
            name = name.removeprefix(checkpoint_prefix)
            break

    if name.startswith("embed_tokens."):
        name = f"model.{name}"
    if name.startswith("model.mtp."):
        name = name.removeprefix("model.")
    if name.startswith("mtp.shared_head.head."):
        return name.replace("mtp.shared_head.head.", "lm_head.", 1)
    if name.startswith("model.shared_head.head."):
        return name.replace("model.shared_head.head.", "lm_head.", 1)
    if name.startswith("shared_head.head."):
        return name.replace("shared_head.head.", "lm_head.", 1)
    if name.startswith("model.lm_head."):
        return name.removeprefix("model.")
    if name.startswith("mtp."):
        return name.replace("mtp.", "model.", 1)
    if name.startswith("model.embed_tokens.") or name.startswith("lm_head."):
        return name
    return None


def _make_draft_vllm_config(
    vllm_config: VllmConfig,
    mtp_start_layer_idx: int,
    num_mtp_layers: int,
) -> VllmConfig:
    """Ensure that the draft model config is set in the vLLM config."""
    speculative_config = vllm_config.speculative_config
    if speculative_config is None or speculative_config.draft_model_config is None:
        raise ValueError("speculative_config.draft_model_config must be set")

    draft_quant_config = get_draft_quant_config(vllm_config)

    # inject packed and ignored modules to the quantization config of draft model
    if draft_quant_config is not None:
        configure_quant_config(draft_quant_config, Qwen4ExpMTP)
        ignored_layers = getattr(draft_quant_config, "ignored_layers", None)
        if ignored_layers:
            setattr(  # noqa: B010
                draft_quant_config,
                "ignored_layers",
                _remap_ignored_layers(ignored_layers, mtp_start_layer_idx),
            )
        exclude_modules = getattr(draft_quant_config, "exclude_modules", None)
        if exclude_modules:
            setattr(  # noqa: B010
                draft_quant_config,
                "exclude_modules",
                _remap_ignored_layers(exclude_modules, mtp_start_layer_idx),
            )
        quantized_layers = getattr(draft_quant_config, "quantized_layers", None)
        if quantized_layers:
            setattr(  # noqa: B010
                draft_quant_config,
                "quantized_layers",
                _remap_quantized_layers(quantized_layers, mtp_start_layer_idx),
            )
        if draft_quant_config.get_name() in ("quark", "compressed-tensors"):
            draft_quant_config.apply_vllm_mapper(
                WeightsMapper(
                    orig_to_new_prefix={
                        f"mtp.layers.{i}.": f"mtp.layers.{mtp_start_layer_idx + i}."
                        for i in range(num_mtp_layers)
                    }
                )
            )

    draft_vllm_config = replace(
        vllm_config,
        model_config=speculative_config.draft_model_config,
    )
    # VllmConfig post-init derives the target quant config, so restore the
    # independently resolved draft quant config after replacement.
    draft_vllm_config.quant_config = draft_quant_config
    return draft_vllm_config


class Qwen4ExpMultiTokenPredictor(nn.Module):
    hf_to_vllm_mapper = Qwen3_5Model.hf_to_vllm_mapper | _EXTRA_WEIGHTS_MAPPER

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()

        model_config = vllm_config.model_config
        config: Qwen4ExpTextConfig = model_config.hf_text_config

        self.config = config
        # MoE SP also enables HC SP, while HC SP can be enabled independently.
        self.use_hc_sequence_parallel = is_hc_sequence_parallel_enabled(vllm_config)
        self.use_sequence_parallel = (
            vllm_config.parallel_config.use_sequence_parallel_moe
        )
        self.vocab_size = config.vocab_size

        self.mtp_start_layer_idx = config.num_hidden_layers
        self.num_mtp_layers = getattr(config, "mtp_num_hidden_layers", 1)

        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count

        # Installed from the target by `load_eagle_model`.
        self.embed_tokens: VocabParallelEmbedding | None = None
        draft_vllm_config = _make_draft_vllm_config(
            vllm_config,
            self.mtp_start_layer_idx,
            self.num_mtp_layers,
        )
        # Shared by the draft QSA layers; the proposer replaces the top-k buffer
        # (here and in every draft module) with the target model's.
        topk_indices_buffer = None
        topk_positions_buffer = None
        if getattr(config, "indexer_n_heads", None) is not None:
            max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
            topk_indices_buffer = torch.empty(
                max_tokens, get_qsa_topk_buffer_width(config), dtype=torch.int32
            )
            # Draft-only: the position each top-k row was selected at, kept
            # with the rows across index-sharing steps.
            spec_cfg = vllm_config.speculative_config
            draft_hf_config = (
                spec_cfg.draft_model_config.hf_config
                if spec_cfg is not None and spec_cfg.draft_model_config is not None
                else draft_vllm_config.model_config.hf_config
            )
            if getattr(draft_hf_config, "index_share_for_mtp_iteration", False):
                topk_positions_buffer = torch.empty(max_tokens, dtype=torch.int64)
        self.topk_indices_buffer = topk_indices_buffer
        self.topk_positions_buffer = topk_positions_buffer
        with set_current_vllm_config(draft_vllm_config, prefix=prefix):
            # residual_linear_shared fusion: fc_embedding projects the token
            # embedding, fc_hidden (shared across HC branches) projects the
            # backbone hidden; the embedding is added as a residual to every
            # branch (see mtp_residual_linear_shared.md).
            self.fc_embedding = ColumnParallelLinear(
                self.hidden_size,
                self.hidden_size,
                gather_output=True,
                bias=False,
                return_bias=False,
                quant_config=draft_vllm_config.quant_config,
                prefix=f"{prefix}.fc_embedding",
            )
            self.fc_hidden = ColumnParallelLinear(
                self.hidden_size,
                self.hidden_size,
                gather_output=True,
                bias=False,
                return_bias=False,
                quant_config=draft_vllm_config.quant_config,
                prefix=f"{prefix}.fc_hidden",
            )
            self.layers = nn.ModuleList(
                Qwen4ExpDecoderLayer(
                    draft_vllm_config,
                    layer_type="indexed_attention",
                    prefix=f"{prefix}.layers.{self.mtp_start_layer_idx + idx}",
                    topk_indices_buffer=topk_indices_buffer,
                )
                for idx in range(self.num_mtp_layers)
            )
        _bind_warm_layers(self.layers)
        for attention in self._iter_qsa_attentions():
            attention.topk_positions_buffer = topk_positions_buffer
        self.fused_shared_expert_layers = get_fused_shared_expert_layers(
            self,
            Qwen4ExpSparseMoeBlock,
            enable_eplb=vllm_config.parallel_config.enable_eplb,
        )

        self.pre_fc_norm_embedding = GemmaRMSNorm(
            self.hidden_size, eps=config.rms_norm_eps
        )
        self.pre_fc_norm_hidden = GemmaRMSNorm(
            self.hidden_size * self.hc_count, eps=config.rms_norm_eps
        )
        # HC final mixer collapses the multi stream into [T, H] for the LM head.
        hc_config = HyperConnectionConfig(
            hc_count=config.hc_count,
            hidden_size=config.hidden_size,
            params_dtype=torch.bfloat16,
            hc_lowrank=config.hc_lowrank,
            rms_norm_eps=config.rms_norm_eps,
            hc_per_branch_norm=True,
        )
        self.hyper_connection_mixer = GatedResidual(
            hc_config,
            use_combine=False,
            prefix=maybe_prefix(prefix, "hyper_connection_mixer"),
        )
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states"], self.hidden_size * self.hc_count
        )

    def _iter_qsa_attentions(self):
        """Yield MTP attention modules that own a QSA indexer."""
        for layer in self.layers:
            attention = getattr(layer, "self_attn", None)
            if (
                attention is not None
                and getattr(attention, "indexer", None) is not None
            ):
                yield attention

    def set_skip_topk(self, skip: bool) -> None:
        """Select on MTP step 0 and reuse its QSA indices on later steps."""
        for attention in self._iter_qsa_attentions():
            attention.indexer.skip_topk = skip

    def compact_topk_indices(self, row_indices: torch.Tensor) -> None:
        """Keep each request's target-aligned step-0 top-k row and its position."""
        num_rows = row_indices.numel()
        for buffer in (self.topk_indices_buffer, self.topk_positions_buffer):
            assert buffer is not None
            buffer[:num_rows].copy_(buffer.index_select(0, row_indices))

    def process_weights_after_loading(self) -> None:
        buffers = (self.topk_indices_buffer, self.topk_positions_buffer)
        if all(buffer is None or not buffer.is_meta for buffer in buffers):
            return
        device = next((p.device for p in self.parameters() if p.is_cuda), None)
        if device is None:
            return
        for buffer in buffers:
            if buffer is not None and buffer.is_meta:
                torch.utils.swap_tensors(
                    buffer, torch.empty_like(buffer, device=device)
                )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        assert self.embed_tokens is not None, (
            "embed_tokens must be shared from the target model before inference"
        )
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        hidden_states: torch.Tensor | None = None,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | IntermediateTensors:
        hc_count = self.hc_count
        hidden_size = self.hidden_size

        assert hidden_states is not None
        if inputs_embeds is None:
            assert input_ids is not None
            inputs_embeds = self.embed_input_ids(input_ids)
        # Both pre-FC norms in one launch; the hidden norm is independent of
        # fc_embedding, so it can be hoisted above it.
        num_tokens = hidden_states.shape[0]
        hidden_states = hidden_states.view(num_tokens, hc_count * hidden_size)
        if (
            _Q38_MTP_NORM
            and 1 <= num_tokens <= 64
            and not envs.VLLM_BATCH_INVARIANT
            and inputs_embeds.is_cuda
            and torch.cuda.get_device_capability(inputs_embeds.device) == (12, 0)
        ):
            inputs_embeds = _q38_norm(self.pre_fc_norm_embedding, inputs_embeds)
            hidden_states = _q38_norm(self.pre_fc_norm_hidden, hidden_states)
        else:
            inputs_embeds, hidden_states = fused_pre_fc_norms_split(
                inputs_embeds,
                hidden_states,
                self.pre_fc_norm_embedding.weight,
                self.pre_fc_norm_hidden.weight,
                self.pre_fc_norm_embedding.variance_epsilon,
            )
        # Embedding branch: pre-norm -> fc_embedding -> [T, H].
        inputs_embeds = self.fc_embedding(inputs_embeds)

        # Backbone hidden is multi-stream [T, hc_count*H] (scheme A:
        # the main model truly emits the pre-final-mixer multi stream
        # on the first step; subsequent steps reuse the prior draft
        # step's multi stream).
        hidden_states = hidden_states.view(num_tokens, hc_count, hidden_size)
        hidden_states = self.fc_hidden(hidden_states)
        hidden_states = hidden_states.flatten(-2)
        prev_block_output = inputs_embeds

        current_step_idx = spec_step_idx % self.num_mtp_layers
        full_num_tokens = positions.shape[-1]
        if self.use_hc_sequence_parallel:
            if (
                self.use_sequence_parallel
                and envs.VLLM_MOE_SKIP_PADDING
                and is_forward_context_available()
            ):
                forward_context = get_forward_context()
                forward_context.is_padding = sp_padding_mask(
                    forward_context.is_padding, hidden_states
                )
            hidden_states = sp_shard(hidden_states)
            # The FC output is already complete and needs only a slice.
            prev_block_output = sp_shard(prev_block_output)
        layer = self.layers[current_step_idx]
        hidden_states, block_output, injection = layer(
            hidden_states=hidden_states,
            prev_block_output=prev_block_output,
            prev_injection=None,
            positions=positions,
            input_ids=None,
            query_start_loc=None,
            ngram_context=None,
        )

        # Finalize. Keep both:
        #   (A) sample_hidden_states [T, H]  -> single stream for the LM head
        #   (B) multi_hidden [T, hc_count*H] -> pre-final-mixer multi stream
        #       for the next draft step (zero extra compute, just kept).
        multi_hidden, sample_hidden_states, _ = (
            self.hyper_connection_mixer.combine_and_mix(
                hidden_states, block_output, injection
            )
        )
        if self.use_hc_sequence_parallel:
            # Gather both outputs together, then restore their contiguous layouts.
            packed_hidden_states = torch.cat(
                [sample_hidden_states, multi_hidden], dim=-1
            )
            packed_hidden_states = sp_all_gather(packed_hidden_states)[:full_num_tokens]
            sample_hidden_states, multi_hidden = packed_hidden_states.split(
                [hidden_size, hc_count * hidden_size], dim=-1
            )
            sample_hidden_states = sample_hidden_states.contiguous()
            multi_hidden = multi_hidden.contiguous()
        return sample_hidden_states, multi_hidden

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        weights = maybe_fuse_shared_experts(
            weights,
            fused_shared_expert_layers=self.fused_shared_expert_layers,
            n_routed_experts=getattr(self.config, "num_experts", 0) or 0,
            n_shared_experts=1,
            ckpt_prefix="mlp.shared_expert",
        )
        mapper = self.hf_to_vllm_mapper | WeightsMapper(
            orig_to_new_substr={"hyper_connection_mixer.block_inject_weight": None}
        )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        return loader.load_weights(weights, mapper=mapper)


class Qwen4ExpMTP(nn.Module, SupportsHCSP, SupportsPP, Qwen4ExpMixtureOfExperts):
    # Declared so the target keeps its input embedding on the last PP rank,
    # where the draft runs (see `spec_decode_needs_target_embed`).
    has_own_embed_tokens = False
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
        "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
        "in_proj_ba": ["in_proj_b", "in_proj_a"],
        "input_mix_weight_down_block_inject": [
            "input_mix_weight_down",
            "block_inject_weight",
            "_input_mix_padding",
        ],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        config: Qwen4ExpTextConfig = vllm_config.model_config.hf_text_config
        self.vllm_config = vllm_config
        self.quant_config = vllm_config.quant_config

        super().__init__()
        self.config = config
        self.model = Qwen4ExpMultiTokenPredictor(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "mtp"),
        )

        # Installed from the target by `load_eagle_model`.
        self.lm_head: ParallelLMHead | None = None

        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )
        self.set_moe_parameters(self.model.layers)
        enable_qwen4_exp_low_latency_gemm(self, vllm_config.model_config.dtype)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        hidden_states: torch.Tensor | None = None,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | IntermediateTensors:
        # Fork and join inside forward, so every capture that runs the MTP
        # layer also closes the warm
        side = (
            _q38_lmh_fork(self)
            if _Q38_LMH_MB > 0 and positions.shape[-1] <= 16
            else None
        )
        out = self.model(
            input_ids,
            positions,
            hidden_states,
            intermediate_tensors,
            inputs_embeds,
            spec_step_idx=spec_step_idx,
        )
        if side is not None:
            from vllm.q38_l2warm import join

            join(side)
        return out

    def compute_logits(
        self, hidden_states: torch.Tensor, spec_step_idx: int = 0
    ) -> torch.Tensor | None:
        assert self.lm_head is not None, (
            "lm_head must be shared from the target model before inference"
        )
        logits = self.logits_processor(self.lm_head, hidden_states)
        if (
            _Q38_DUMP_DRAFT_H
            and logits is not None
            and not torch.cuda.is_current_stream_capturing()
        ):
            _q38_dump_draft(hidden_states, logits)
        return logits

    def get_top_tokens(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # greedy draft tokens for the local-argmax path; Q38_SPH=1 -> sparse
        # draft head
        sph = getattr(self, "_q38_sph", None)
        if sph is not None and getattr(
            self, "_q38_sph_on", True
        ):  # off for the first draft step
            return sph.top_tokens(hidden_states)
        assert self.lm_head is not None, (
            "lm_head must be shared from the target model before inference"
        )
        return self.logits_processor.get_top_tokens(self.lm_head, hidden_states)

    def get_top_k_logprobs(
        self, hidden_states: torch.Tensor, k: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # A dynamic draft tree's top-k children and their
        # log-probabilities on the local-argmax path: the sparse draft head's candidates
        # (approximate normaliser) when it is on, else the dense head
        sph = getattr(self, "_q38_sph", None)
        if sph is not None and getattr(self, "_q38_sph_on", True):
            return sph.top_k_logprobs(hidden_states, k)
        logits = self.compute_logits(hidden_states).float()
        top = logits.topk(k, dim=-1)
        return top.indices, top.values - torch.logsumexp(logits, dim=-1, keepdim=True)

    def q38_build_sparse_head(
        self, target_weight=None
    ) -> None:  # The target's BF16 head
        # called by the MTP speculator right after the lm_head is shared,
        # before any graph capture
        if not _Q38_SPH or getattr(self, "_q38_sph", None) is not None:
            return
        import os

        from vllm.q38_sparse_head import SparseDraftHead

        w, src = _q38_find_bf16_head(self, target_weight)
        print(f"q38 sparse head weight source: {src}", flush=True)
        if w is None or w.dtype != torch.bfloat16 or w.dim() != 2:
            raise RuntimeError(
                "q38: Q38_SPH=1 needs the shared BF16 lm_head (leave "
                "draft_lm_head_quantization unset)"
            )
        self._q38_sph = SparseDraftHead(
            w,
            rank=int(os.environ.get("Q38_SPH_RANK", "64")),
            chunk=int(os.environ.get("Q38_SPH_CHUNK", "256")),
            cand=int(os.environ.get("Q38_SPH_CAND", "2")),
        )
        print(
            f"q38 sparse draft head: vocab {self._q38_sph.vocab}, rank "
            f"{self._q38_sph.rank} "
            f"(energy {self._q38_sph.energy:.4f}), chunk {self._q38_sph.chunk}, cand "
            f"{self._q38_sph.cand}",
            flush=True,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        def remap_weight_names():
            for name, weight in weights:
                remapped_name = _remap_mtp_weight_name(name)
                if remapped_name is not None and not remapped_name.startswith(
                    ("lm_head.", "model.embed_tokens.")
                ):
                    yield remapped_name, weight

        mapper = WeightsMapper(
            orig_to_new_substr={"hyper_connection_mixer.block_inject_weight": None}
        )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        return loader.load_weights(remap_weight_names(), mapper=mapper)


__all__ = ["Qwen4ExpMTP", "Qwen4ExpMultiTokenPredictor"]
