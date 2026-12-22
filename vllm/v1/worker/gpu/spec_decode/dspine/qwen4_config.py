# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from vllm.v1.worker.gpu.spec_decode.dspine.config import DSpineSpeculatorConfig

if TYPE_CHECKING:
    from transformers import PreTrainedConfig

    from vllm.config import SpeculativeConfig, VllmConfig

_TARGET_LAYER_IDS = (19, 23, 27, 31, 35)
_QSA_TARGET_LAYERS = (23, 27, 31, 35, 39)
_GDN_LAYER_MAP = (None, None, 34, 34, 38)
_GDN_MODES = ("none", "none", "readonly", "inblock_wy", "inblock_wy")
_EXPECTED_AUX_LAYERS = (20, 24, 28, 32, 34, 36, 38)


def _as_int(value: Any, name: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"DSpine2 config field {name!r} must be an integer.") from exc


def _tuple_or_error(value: Any, name: str) -> tuple[Any, ...]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"DSpine2 config field {name!r} must be a list or tuple.")
    return tuple(value)


def parse_dspine2_config(hf_config: PreTrainedConfig) -> dict[str, Any]:
    """Parse and validate the Qwen4-DSpine2 v2 checkpoint contract."""
    raw = getattr(hf_config, "dspine2_config", None)
    if not isinstance(raw, dict):
        raise ValueError(
            "DSpine2 draft config requires a top-level 'dspine2_config' mapping."
        )
    dflash = getattr(hf_config, "dflash_config", None)
    if not isinstance(dflash, dict):
        dflash = {}

    version = _as_int(raw.get("version", -1), "version")
    if version != 2:
        raise ValueError(f"DSpine2 requires version 2, got {version}.")
    block_size = _as_int(raw.get("block_size", 8), "block_size")
    num_proposals = _as_int(raw.get("num_proposals", block_size - 1), "num_proposals")
    if block_size != 8 or num_proposals != 7:
        raise ValueError(
            "DSpine2 b8 requires block_size=8 and num_proposals=7, "
            f"got block_size={block_size}, num_proposals={num_proposals}."
        )

    target_layer_ids = _tuple_or_error(
        raw.get("target_layer_ids", dflash.get("target_layer_ids")),
        "target_layer_ids",
    )
    target_layer_ids = tuple(_as_int(x, "target_layer_ids") for x in target_layer_ids)
    if target_layer_ids != _TARGET_LAYER_IDS:
        raise ValueError(
            f"DSpine2 checkpoint expects target_layer_ids={_TARGET_LAYER_IDS}, "
            f"got {target_layer_ids}."
        )
    dflash_target_layer_ids = dflash.get("target_layer_ids")
    if dflash_target_layer_ids is not None:
        dflash_target_layer_ids = tuple(
            _as_int(x, "dflash_config.target_layer_ids")
            for x in _tuple_or_error(
                dflash_target_layer_ids, "dflash_config.target_layer_ids"
            )
        )
        if dflash_target_layer_ids != target_layer_ids:
            raise ValueError(
                "dflash_config.target_layer_ids conflicts with "
                "dspine2_config.target_layer_ids: "
                f"{dflash_target_layer_ids} != {target_layer_ids}."
            )
    dflash_block_size = dflash.get("block_size")
    if (
        dflash_block_size is not None
        and _as_int(dflash_block_size, "dflash_config.block_size") != block_size
    ):
        raise ValueError(
            "dflash_config.block_size conflicts with dspine2_config.block_size: "
            f"{dflash_block_size} != {block_size}."
        )

    qsa_target_layers = tuple(
        _as_int(x, "qsa_target_layers")
        for x in _tuple_or_error(raw.get("qsa_target_layers"), "qsa_target_layers")
    )
    if qsa_target_layers != _QSA_TARGET_LAYERS:
        raise ValueError(
            f"DSpine2 checkpoint expects qsa_target_layers={_QSA_TARGET_LAYERS}, "
            f"got {qsa_target_layers}."
        )
    gdn_layer_map = tuple(
        None if x is None else _as_int(x, "gdn_layer_map")
        for x in _tuple_or_error(raw.get("gdn_layer_map"), "gdn_layer_map")
    )
    if gdn_layer_map != _GDN_LAYER_MAP:
        raise ValueError(
            f"DSpine2 checkpoint expects gdn_layer_map={_GDN_LAYER_MAP}, "
            f"got {gdn_layer_map}."
        )
    gdn_modes = tuple(
        str(x) for x in _tuple_or_error(raw.get("gdn_modes"), "gdn_modes")
    )
    if gdn_modes != _GDN_MODES:
        raise ValueError(
            f"DSpine2 checkpoint expects gdn_modes={_GDN_MODES}, got {gdn_modes}."
        )

    expected = {
        "num_hidden_layers": 5,
        "hidden_size": 2048,
        "vocab_size": 248320,
        "qsa_head_dim": 256,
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
        "qsp_num_clusters": 1024,
        "qsp_cluster_cap": 256,
        "qsp_top_clusters": 2,
        "qsp_translator_rank": 384,
        "qsp_spine_dim": 512,
        "qsp_num_heads": 8,
        "tail_mode": "causal_dual",
        "tail_intermediate_size": 2048,
        "tail_num_heads": 16,
        "k_sel": 2048,
        "w_loc": 512,
        "pass1_topk_cand": 1024,
    }
    for key, value in expected.items():
        actual = raw.get(key, value)
        if isinstance(value, bool):
            ok = bool(actual) is value
        elif isinstance(value, int):
            ok = _as_int(actual, key) == value
        else:
            ok = str(actual) == value
        if not ok:
            raise ValueError(f"DSpine2 requires {key}={value!r}, got {actual!r}.")

    architectures = getattr(hf_config, "architectures", None) or ()
    if "Qwen4DSpine2DraftModel" not in architectures:
        raise ValueError(
            "DSpine2 draft checkpoint must declare architecture "
            "'Qwen4DSpine2DraftModel'."
        )
    if getattr(hf_config, "has_embed_tokens", None) is not False:
        raise ValueError(
            "Qwen4DSpine2DraftModel requires has_embed_tokens=false so it "
            "binds the target vocabulary."
        )

    attention_aux_layers = tuple(lid + 1 for lid in target_layer_ids)
    gdn_aux_layers = tuple(
        sorted(
            {
                lid
                for lid, mode in zip(gdn_layer_map, gdn_modes)
                if lid is not None and mode != "none"
            }
        )
    )
    aux_layers = tuple(sorted(set(attention_aux_layers) | set(gdn_aux_layers)))
    if aux_layers != _EXPECTED_AUX_LAYERS:
        raise ValueError(
            "DSpine2 auxiliary capture layers are inconsistent: expected "
            f"{_EXPECTED_AUX_LAYERS}, got {aux_layers}."
        )
    if tuple(aux_layers.index(lid) for lid in gdn_aux_layers) != (4, 6):
        raise ValueError(
            "DSpine2 requires GDN boundary layers at auxiliary positions 4 and 6."
        )

    return {
        "version": version,
        "block_size": block_size,
        "num_proposals": num_proposals,
        "target_layer_ids": target_layer_ids,
        "qsa_target_layers": qsa_target_layers,
        "gdn_layer_map": gdn_layer_map,
        "gdn_modes": gdn_modes,
        "aux_layers": aux_layers,
        "attention_aux_layers": attention_aux_layers,
        "gdn_aux_layers": gdn_aux_layers,
        "qsa_num_heads": 16,
        "qsa_num_kv_heads": 2,
        "qsa_head_dim": 256,
        "qsa_rotary_dim": 64,
        "num_hidden_layers": 5,
        "hidden_size": 2048,
        "vocab_size": 248320,
        "k_sel": 2048,
        "w_loc": 512,
        "pass1_topk_cand": 1024,
    }


class DSpine2SpeculatorConfig(DSpineSpeculatorConfig):
    """DSpine with read-only target state instead of projected draft KV."""

    speculator_class = "vllm.v1.worker.gpu.spec_decode.dspine.qwen4.DSpine2Speculator"
    projects_context_kv = False
    runs_bf16_draft_with_fp16_target = False

    @property
    def num_lookahead_tokens(self) -> int:
        # The anchor and seven proposals never occupy draft KV slots.
        return 0

    @property
    def num_prefill_lookahead_tokens(self) -> int:
        return 0

    @classmethod
    def apply_options(cls, spec: SpeculativeConfig) -> None:
        # Both explicit DFlash and checkpoint detection have wrapped the
        # draft at this point. Keep the shared DFlash setup unchanged.
        draft = spec.draft_model_config
        hf_config = draft.hf_config
        target_hf_config = spec.target_model_config.hf_text_config

        parsed = parse_dspine2_config(hf_config)

        if spec.num_speculative_tokens != parsed["num_proposals"]:
            raise ValueError("Qwen4 DSpine2 b8 requires num_speculative_tokens=7.")
        checkpoint = getattr(hf_config, "model", hf_config)
        if getattr(checkpoint, "model_type", None) != "qwen3":
            raise ValueError("DSpine2 draft checkpoint must use model_type='qwen3'.")
        if getattr(target_hf_config, "model_type", None) not in (
            "qwen4_exp",
            "qwen4_exp_text",
            "qwen4_moe_text",
        ):
            raise ValueError("DSpine2 requires a Qwen4Exp target.")
        if getattr(draft, "dtype", None) not in (None, torch.bfloat16):
            raise ValueError(
                "DSpine2 first version requires a BF16 draft model, "
                f"got dtype={draft.dtype}."
            )
        if getattr(draft, "get_vocab_size", lambda: None)() not in (None, 248320):
            raise ValueError(
                "DSpine2 draft vocabulary must match the 248320-token target."
            )

        target_layer_types = tuple(getattr(target_hf_config, "layer_types", None) or ())
        if len(target_layer_types) != 40:
            raise ValueError(
                "Qwen4 DSpine2 target must have 40 decoder layers, "
                f"got {len(target_layer_types)}."
            )
        for layer_id in parsed["qsa_target_layers"]:
            if target_layer_types[layer_id] not in (
                "indexed_attention",
                "full_attention",
            ):
                raise ValueError(
                    f"DSpine2 QSA source layer {layer_id} must be full attention, "
                    f"got {target_layer_types[layer_id]!r}."
                )
        for layer_id in parsed["aux_layers"]:
            if target_layer_types[layer_id] != "linear_attention":
                raise ValueError(
                    f"DSpine2 auxiliary layer {layer_id} must be linear attention, "
                    f"got {target_layer_types[layer_id]!r}."
                )

        explicit_source = getattr(hf_config, "aux_hidden_state", None)
        if explicit_source not in (None, "", "hc_mix"):
            raise ValueError(
                "Qwen4 DSpine2 requires aux_hidden_state='hc_mix'; "
                f"got conflicting override {explicit_source!r}."
            )
        hf_config.aux_hidden_state = "hc_mix"
        hf_config.eagle_aux_hidden_state_layer_ids = list(parsed["aux_layers"])

        tp_size = spec.target_parallel_config.tensor_parallel_size
        if parsed["qsa_num_heads"] % tp_size or 16 % tp_size or 32 % tp_size:
            raise ValueError(
                "Qwen4 DSpine2 requires TP size to divide 16 QSA heads and "
                f"16/32 GDN heads, got TP={tp_size}."
            )

    def verify_and_update_config(self, vllm_config: VllmConfig) -> None:
        spec_config = self.spec_config
        parallel_config = vllm_config.parallel_config
        if parallel_config.pipeline_parallel_size != 1:
            raise NotImplementedError(
                "Qwen4Exp DSpine2 requires pipeline_parallel_size == 1."
            )
        if (
            parallel_config.tensor_parallel_size
            != spec_config.draft_tensor_parallel_size
        ):
            raise NotImplementedError(
                "Qwen4Exp DSpine2 requires draft and target to use the same TP size."
            )
        if parallel_config.decode_context_parallel_size != 1:
            raise NotImplementedError(
                "Qwen4Exp DSpine2 requires decode_context_parallel_size == 1."
            )
        if parallel_config.data_parallel_size != 1:
            raise NotImplementedError(
                "Qwen4Exp DSpine2 requires data_parallel_size == 1."
            )
        if parallel_config.prefill_context_parallel_size != 1:
            raise NotImplementedError(
                "Qwen4Exp DSpine2 requires prefill_context_parallel_size == 1."
            )
        cache_config = vllm_config.cache_config
        if cache_config.use_replayssm or cache_config.use_kda_recoverssm:
            raise NotImplementedError(
                "Qwen4Exp DSpine2 does not support ReplaySSM/RecoverSSM."
            )
        if spec_config.enable_adaptive_verification:
            raise ValueError("Qwen4Exp DSpine2 does not support adaptive verification.")
        if spec_config.draft_early_exit:
            raise NotImplementedError(
                "Qwen4Exp DSpine2 does not support draft early exit."
            )
        if spec_config.uses_dynamic_speculative_decoding():
            raise NotImplementedError(
                "Qwen4Exp DSpine2 does not support dynamic speculative decoding."
            )
        if spec_config.draft_sample_method != "greedy":
            raise NotImplementedError(
                "Qwen4Exp DSpine2 first version supports greedy drafting only."
            )
        if spec_config.rejection_sample_method != "standard":
            raise NotImplementedError(
                "Qwen4Exp DSpine2 requires standard rejection sampling."
            )
        if vllm_config.lora_config is not None:
            raise NotImplementedError("Qwen4Exp DSpine2 does not support LoRA.")
        # Request-local boundary state cannot be restored from a prefix hit.
        cache_config.enable_prefix_caching = False
        vllm_config.scheduler_config.async_scheduling = False
        vllm_config.model_config.enforce_eager = True
