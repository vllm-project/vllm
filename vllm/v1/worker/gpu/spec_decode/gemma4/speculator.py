# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gemma4 MTP (Multi-Token Prediction) speculator for speculative decoding.

The Gemma4 assistant model runs all decoder layers per draft step
(producing one token), and all its attention layers share KV cache
with the target model via cross-model KV sharing.
"""

from collections import defaultdict

import torch.nn as nn

from vllm.compilation.backends import set_model_tag
from vllm.config import VllmConfig, replace
from vllm.distributed.parallel_state import in_single_pp_stage
from vllm.logger import init_logger
from vllm.model_executor.model_loader import get_model
from vllm.model_executor.model_loader.utils import get_draft_load_config
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    TargetDependentARSpeculator,
)

logger = init_logger(__name__)


def _copy_target_kv_scales(attn: nn.Module, target_attn: nn.Module) -> None:
    """Copy target KV scales while preserving their tensor representation.

    Default attention scales are scalar buffers, while some quantization
    methods replace them with length-one or per-head parameters. Preserve the
    draft layer's registration type so the shared KV cache is interpreted with
    the target's values and shapes without aliasing target parameters.
    """
    for scale_name in ("_k_scale", "_v_scale"):
        draft_scale = getattr(attn, scale_name)
        target_scale = getattr(target_attn, scale_name)
        scale = target_scale.detach().clone()
        if isinstance(draft_scale, nn.Parameter):
            scale = nn.Parameter(scale, requires_grad=False)
        setattr(attn, scale_name, scale)
    for scale_name in ("_k_scale_float", "_v_scale_float"):
        setattr(attn, scale_name, getattr(target_attn, scale_name))
    for scale_name in ("_k_scale_cpu", "_v_scale_cpu"):
        getattr(attn, scale_name).copy_(getattr(target_attn, scale_name))


class Gemma4Speculator(TargetDependentARSpeculator):
    @property
    def advance_draft_positions(self) -> bool:
        # Gemma4 MTP is Q-only and reads K/V from the target's existing cache.
        # No new KV slots are written, so positions and seq_lens stay fixed.
        return False

    def load_draft_model(
        self,
        target_model: nn.Module,
        target_attn_layer_names: set[str],
    ) -> nn.Module:
        draft_vllm_config = self._create_draft_vllm_config()
        with set_model_tag("eagle_head"):
            draft_model = get_model(
                vllm_config=draft_vllm_config,
                model_config=self.speculative_config.draft_model_config,
                load_config=get_draft_load_config(draft_vllm_config),
            )
        self._setup_gemma4_kv_sharing(draft_model, target_attn_layer_names)
        self._share_embeddings(draft_model, target_model)
        self.use_local_argmax_reduction = (
            not self.use_draft_logits and not self.use_acceptance_estimator
        )
        self._configure_relaxed_mtp()
        return draft_model

    def _configure_relaxed_mtp(self) -> None:
        import os

        from vllm.model_executor.models.gemma4 import set_gemma4_moe_cap
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
            set_v2_cot_lenience,
        )

        relaxed_flag = bool(
            getattr(self.speculative_config, "enable_relaxed_mtp", False)
            or os.environ.get("VLLM_GEMMA4_RELAXED_MTP", "0") == "1"
        )
        cap_s = int(
            os.environ.get(
                "VLLM_GEMMA4_MOE_CAP_S",
                getattr(self.speculative_config, "moe_expert_cap", 0)
                or (14 if relaxed_flag else 0),
            )
        )
        cot_margin = float(
            os.environ.get(
                "VLLM_GEMMA4_COT_LENIENCE_MARGIN",
                getattr(self.speculative_config, "cot_lenience_margin", 0.0)
                or (1.8 if relaxed_flag else 0.0),
            )
        )
        set_gemma4_moe_cap(cap_s, 1 + self.num_speculative_steps, self.device)
        set_v2_cot_lenience(cot_margin)

    def _create_draft_vllm_config(self) -> VllmConfig:
        """Preserve the target's forced TRITON_ATTN backend for draft layers.

        Gemma4 forces TRITON_ATTN due to heterogeneous head dimensions
        (head_dim=256 sliding, global_head_dim=512 full). The base class
        resets attention_config.backend to None for draft models, causing
        sliding layers to fall back to FLASH_ATTN which cannot handle
        KV-shared cache. Override to carry the target's backend through.
        """
        draft_model_config = self.speculative_config.draft_model_config
        draft_vllm_config = replace(
            self.speculative_config.apply_draft_eplb_overrides(self.vllm_config),
            model_config=draft_model_config,
        )
        target_backend = self.vllm_config.attention_config.backend
        if target_backend is not None:
            draft_vllm_config = replace(
                draft_vllm_config,
                attention_config=replace(
                    draft_vllm_config.attention_config,
                    backend=target_backend,
                ),
            )
        return draft_vllm_config

    def _setup_gemma4_kv_sharing(
        self,
        model: nn.Module,
        target_attn_layer_names: set[str],
    ) -> None:
        """Wire draft layers to share KV and KV scales with the target model.

        Each draft decoder layer is mapped to the last non-KV-shared
        target layer of the same attention type (sliding or full).
        """
        draft_config = self.speculative_config.draft_model_config.hf_config
        draft_text_config = draft_config.get_text_config()
        target_config = self.vllm_config.model_config.hf_config
        target_text_config = target_config.get_text_config()
        target_layer_types = getattr(target_text_config, "layer_types", [])

        if not (hasattr(model, "model") and hasattr(model.model, "layers")):
            return

        target_num_kv_shared = getattr(target_text_config, "num_kv_shared_layers", 0)
        target_num_layers = getattr(
            target_text_config, "num_hidden_layers", len(target_layer_types)
        )
        num_non_shared = target_num_layers - target_num_kv_shared
        type_to_target_indices: dict[str, list[int]] = defaultdict(list)
        for idx, lt in enumerate(target_layer_types[:num_non_shared]):
            type_to_target_indices[lt].append(idx)

        target_prefix = "model.layers"
        for name in target_attn_layer_names:
            if ".layers." in name:
                target_prefix = name.split(".layers.")[0] + ".layers"
                break

        draft_layer_types = getattr(draft_text_config, "layer_types", [])
        for draft_idx, layer in enumerate(model.model.layers):
            if not hasattr(layer, "self_attn"):
                continue
            attn = getattr(layer.self_attn, "attn", None)
            if attn is None:
                continue

            draft_layer_type = (
                draft_layer_types[draft_idx]
                if draft_idx < len(draft_layer_types)
                else "full_attention"
            )
            candidates = type_to_target_indices.get(draft_layer_type, [])
            if not candidates:
                logger.warning(
                    "No target layer of type '%s' for draft layer %d",
                    draft_layer_type,
                    draft_idx,
                )
                continue

            target_idx = candidates[-1]
            target_layer_name = f"{target_prefix}.{target_idx}.self_attn.attn"
            attn.kv_sharing_target_layer_name = target_layer_name

            # KV-cache sharing aliases the cache tensor during allocation, but
            # the quantization scales live on the Attention modules themselves.
            # The BF16 draft model has no quantization config, so its K/V scales
            # otherwise remain at the default 1.0 while it reads the target's
            # calibrated FP8 cache.
            target_attn = self.vllm_config.compilation_config.static_forward_context[
                target_layer_name
            ]
            _copy_target_kv_scales(attn, target_attn)

            logger.info(
                "Gemma4 MTP: draft layer %d (%s) -> %s",
                draft_idx,
                draft_layer_type,
                target_layer_name,
            )

    def _share_embeddings(
        self,
        draft_model: nn.Module,
        target_model: nn.Module,
    ) -> None:
        target_language_model = (
            target_model.get_language_model()
            if hasattr(target_model, "get_language_model")
            else target_model
        )
        if not in_single_pp_stage():
            target_embed = getattr(target_language_model.model, "embed_tokens", None)
            if target_embed is not None:
                del draft_model.model.embed_tokens
                draft_model.model.embed_tokens = target_embed
