# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from vllm.v1.worker.gpu.spec_decode.dflash2.config import DFlash2SpeculatorConfig

if TYPE_CHECKING:
    from transformers import PreTrainedConfig

    from vllm.config import SpeculativeConfig, VllmConfig


class DSpineSpeculatorConfig(DFlash2SpeculatorConfig):
    speculator_class = (
        "vllm.v1.worker.gpu.spec_decode.dspine.speculator.DSpineSpeculator"
    )
    # Draft-side watermarking isn't validated for DSpine drafting yet.
    supports_watermarking = False


class DSpine2SpeculatorConfig(DSpineSpeculatorConfig):
    """Qwen4 b8 queries target state without projecting or writing draft KV."""

    speculator_class = (
        "vllm.v1.worker.gpu.spec_decode.dspine.speculator.DSpine2Speculator"
    )
    projects_context_kv = False
    runs_bf16_draft_with_fp16_target = False

    # The b8 weights fix these layer assignments. Feature taps are numbered
    # after the target block, whereas GDN consumes the input to its block.
    block_size = 8
    target_layers = (19, 23, 27, 31, 35)
    qsa_layers = (23, 27, 31, 35, 39)
    gdn_layer_map = (None, None, 34, 34, 38)
    gdn_modes = ("none", "none", "readonly", "inblock_wy", "inblock_wy")
    gdn_layers = tuple(sorted({i for i in gdn_layer_map if i is not None}))
    feature_layers = tuple(i + 1 for i in target_layers)
    aux_layers = tuple(sorted(set(feature_layers + gdn_layers)))
    k_sel = 2048
    w_loc = 512
    qsa_head_dim = 256
    pass1_topk = 1024
    qsp_hop_layers = (3, 4)
    qsp_top_m = 16
    qsp_minimal_spine = True
    tail_use_self_attn = False

    @property
    def num_lookahead_tokens(self) -> int:
        return 0

    @property
    def num_prefill_lookahead_tokens(self) -> int:
        return 0

    @classmethod
    def _validate_checkpoint(cls, hf: PreTrainedConfig) -> None:
        raw = getattr(hf, "dspine2_config", None)
        if not isinstance(raw, dict) or raw.get("version") != 2:
            raise ValueError("DSpine2 requires dspine2_config version 2.")
        if "Qwen4DSpine2DraftModel" not in (getattr(hf, "architectures", None) or ()):
            raise ValueError("DSpine2 requires Qwen4DSpine2DraftModel.")
        if getattr(hf, "has_embed_tokens", None) is not False:
            raise ValueError("DSpine2 must use the target embedding.")
        dflash = getattr(hf, "dflash_config", None) or {}
        if (
            not isinstance(dflash, dict)
            or dflash.get("zero_draft_kv", True) is not True
        ):
            raise ValueError("DSpine2 requires zero_draft_kv.")
        if dflash.get("block_size", cls.block_size) != cls.block_size:
            raise ValueError("dflash_config.block_size conflicts with DSpine2 b8.")
        targets = dflash.get("target_layer_ids", cls.target_layers)
        if (
            not isinstance(targets, (list, tuple))
            or tuple(targets) != cls.target_layers
        ):
            raise ValueError("Conflicting dflash_config.target_layer_ids.")
        for key, layers in (
            ("target_layer_ids", cls.target_layers),
            ("qsa_target_layers", cls.qsa_layers),
            ("gdn_layer_map", cls.gdn_layer_map),
            ("gdn_modes", cls.gdn_modes),
        ):
            actual = raw.get(
                key, dflash.get(key) if key == "target_layer_ids" else None
            )
            if not isinstance(actual, (list, tuple)) or tuple(actual) != layers:
                raise ValueError(f"DSpine2 requires {key}={layers}, got {actual!r}.")

        # Some checkpoint revisions only specify dimensions at the top level.
        dimensions = {
            "block_size": cls.block_size,
            "num_proposals": cls.block_size - 1,
            "num_hidden_layers": len(cls.qsa_layers),
            "hidden_size": 2048,
            "vocab_size": 248320,
        }
        for key, value in dimensions.items():
            if getattr(hf, key, value) != value:
                raise ValueError(f"DSpine2 requires {key}={value}.")
        new_schema = bool(raw.get("qsp_minimal_spine", False))
        expected = {
            **dimensions,
            "qsa_head_dim": cls.qsa_head_dim,
            "qsa_rotary_dim": 64,
            "qsa_num_heads": 16,
            "qsa_num_kv_heads": 2,
            "qsa_use_qo_adapter": True,
            "use_sublayer_conv": True,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "aux_fusion_rank": 512,
            "ctx_slot_rank": 512,
            "enable_clsm_gdn": True,
            "enable_qsp_bridge": True,
            "qsp_core_k": 8192,
            **(
                {}
                if new_schema
                else {
                    "qsp_num_clusters": 1024,
                    "qsp_cluster_cap": 256,
                    "qsp_top_clusters": 2,
                }
            ),
            "qsp_translator_rank": 384,
            "qsp_spine_dim": 512,
            "qsp_num_heads": 8,
            "tail_mode": "causal_dual",
            "tail_intermediate_size": 4096 if new_schema else 2048,
            "tail_num_heads": 16,
            "k_sel": cls.k_sel,
            "w_loc": cls.w_loc,
            "pass1_topk_cand": cls.pass1_topk,
        }
        for key, value in expected.items():
            actual = raw.get(key, value)
            if actual != value or isinstance(actual, bool) != isinstance(value, bool):
                raise ValueError(f"DSpine2 requires {key}={value!r}, got {actual!r}.")
        if new_schema:
            for key, value in {
                "use_per_layer_ctx_inject": True,
                "clsm_gate_mode": "static",
                "qsp_top_m": 16,
                "qsp_inject_pos": "pre_mlp",
                "qsp_hop_layers": [3, 4],
                "qsp_minimal_spine": True,
                "tail_use_self_attn": False,
                "tail_use_lm_head_emb": False,
            }.items():
                if raw.get(key) != value:
                    raise ValueError(f"DSpine2 new schema requires {key}={value!r}.")

    @classmethod
    def apply_options(cls, spec: SpeculativeConfig) -> None:
        # DFlash has already wrapped the checkpoint for both explicit and
        # inferred methods. Validate once before the model and worker load.
        draft = spec.draft_model_config
        hf = draft.hf_config
        cls._validate_checkpoint(hf)
        target = spec.target_model_config.hf_text_config
        if spec.num_speculative_tokens != cls.block_size - 1:
            raise ValueError("Qwen4 DSpine2 b8 requires num_speculative_tokens=7.")
        if getattr(hf, "model", hf).model_type != "qwen3":
            raise ValueError("DSpine2 draft checkpoint must use model_type='qwen3'.")
        if target.model_type not in ("qwen4_exp", "qwen4_exp_text", "qwen4_moe_text"):
            raise ValueError("DSpine2 requires a Qwen4Exp target.")
        if draft.dtype != torch.bfloat16:
            raise ValueError("DSpine2 requires a BF16 draft.")
        layers = getattr(target, "layer_types", None) or ()
        if len(layers) != 40:
            raise ValueError("Qwen4 DSpine2 requires 40 target layers.")
        for i in cls.qsa_layers:
            if layers[i] not in ("indexed_attention", "full_attention"):
                raise ValueError(f"DSpine2 requires QSA at target layer {i}.")
        for i in cls.aux_layers:
            if layers[i] != "linear_attention":
                raise ValueError(f"DSpine2 requires linear attention at layer {i}.")
        if getattr(hf, "aux_hidden_state", None) not in (None, "", "hc_mix"):
            raise ValueError("DSpine2 requires hc_mix, got conflicting override.")
        if 16 % spec.target_parallel_config.tensor_parallel_size:
            raise ValueError(
                "DSpine2 requires TP to divide 16 QSA and 16/32 GDN heads."
            )
        hf.aux_hidden_state = "hc_mix"
        hf.eagle_aux_hidden_state_layer_ids = list(cls.aux_layers)

    def verify_and_update_config(self, vllm_config: VllmConfig) -> None:
        spec = self.spec_config
        parallel = vllm_config.parallel_config
        for size in (
            "pipeline_parallel_size",
            "decode_context_parallel_size",
            "data_parallel_size",
            "prefill_context_parallel_size",
        ):
            if getattr(parallel, size) != 1:
                raise NotImplementedError(f"DSpine2 requires {size} == 1.")
        # A remote prefix can skip the rows needed to seed both GDN convolutions.
        # PP auxiliary-state relay only covers the current forward pass.
        transfer = vllm_config.kv_transfer_config
        if transfer is not None and transfer.is_kv_consumer:
            raise NotImplementedError(
                "DSpine2 cannot restore GDN input history from remote KV."
            )
        if parallel.tensor_parallel_size != spec.draft_tensor_parallel_size:
            raise NotImplementedError("DSpine2 requires matching target and draft TP.")
        cache = vllm_config.cache_config
        if cache.use_replayssm or cache.use_kda_recoverssm:
            raise NotImplementedError("DSpine2 does not support ReplaySSM/RecoverSSM.")
        if (
            spec.enable_adaptive_verification
            or spec.draft_early_exit
            or spec.uses_dynamic_speculative_decoding()
        ):
            raise ValueError("DSpine2 requires fixed-length verification.")
        if (
            spec.draft_sample_method != "greedy"
            or spec.rejection_sample_method != "standard"
        ):
            raise NotImplementedError(
                "DSpine2 needs greedy drafts and standard rejection."
            )
        if vllm_config.lora_config is not None:
            raise NotImplementedError("DSpine2 does not support LoRA.")
        # Request-local boundary state cannot be restored from a prefix hit.
        cache.enable_prefix_caching = False
        vllm_config.scheduler_config.async_scheduling = False
        # Draft graph capture is opt-in, independent of target graph capture.
        if spec.enforce_eager is None:
            spec.enforce_eager = True
