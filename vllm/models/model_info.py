# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`ModelInfo`: what a model implementation supports, declared in its registry
entry so core reads it without importing the model. Import-light on purpose."""

from collections.abc import Set
from dataclasses import dataclass

# Engine features: general models handle them all; only specialized directories
# list the ones they handle.
ENGINE_FEATURES = (
    "sleep_mode",
    "weight_reload",
    "batch_invariance",
    "kv_transfer",
    "elastic_ep",
    "kv_offload",
    "weight_offload",
    "routed_expert_capture",
    "dynamic_speculation",
)
# Model capabilities, declared by every model.
CAPABILITIES = (
    "lora",
    "eplb",
    "multimodal",
    "prompt_embeds",
    "pp",
    "hc_sp",
    "replayssm",
    "kv_cache_grouping",
    "multi_kv_head_dcp",
    "mm_encoder_tp_data",
    "mm_device_normalize",
)
TASKS = ("generate", "pooling", "transcription", "transcription_only")
KINDS = ("default", "hybrid", "attention_free")
INPUTS = ("raw_tokens", "mm_raw_only")


@dataclass(frozen=True, kw_only=True)
class ModelInfo:
    """One model class's declaration (its registry entry or `register_model`).
    Defaults describe a plain text decoder without LoRA or PP. Set fields are
    stored as frozensets, so declarations stay immutable and hashable."""

    features: Set[str] = frozenset()
    # What it serves, and its scoring and default pooling.
    tasks: Set[str] = frozenset({"generate"})
    score_type: str = "bi-encoder"
    seq_pooling: str = "LAST"
    tok_pooling: str = "ALL"
    # Structure: attention type, layer kind, and recurrent state.
    attn_type: str = "decoder"
    kind: str = "default"
    has_inner_state: bool = False
    has_noops: bool = False
    # The sparse-attention indexer key dtype "auto" means; None: no indexer.
    indexer_kv_dtype: str | None = None
    # Raw inputs it needs: "raw_tokens", "mm_raw_only" (multimodal only).
    inputs: Set[str] = frozenset()
    # Draft models: speculator config class (qualified name).
    speculator_config_class: str | None = None
    # Multimodal: supported video pruning methods.
    video_pruning_methods: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("features", "tasks", "inputs"):
            object.__setattr__(self, name, frozenset(getattr(self, name)))
        for name, value, allowed in (
            ("features", self.features, ENGINE_FEATURES + CAPABILITIES),
            ("tasks", self.tasks, TASKS),
            ("kind", {self.kind}, KINDS),
            ("inputs", self.inputs, INPUTS),
        ):
            if unknown := set(value) - set(allowed):
                raise ValueError(f"ModelInfo {name} {sorted(unknown)} not in {allowed}")
