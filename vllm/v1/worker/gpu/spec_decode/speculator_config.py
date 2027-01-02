# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-speculator configuration.

Each speculator has a `SpeculatorConfig` subclass, in a `config.py` next to its
V2 model runner implementation, which sets up `SpeculativeConfig` for it,
describes its behavior to code outside the speculator (queried through
`SpeculativeConfig.speculator_config` rather than by method name), and names
its implementation class. Config modules must not import the speculators, as
they're used in every process. Custom speculators are registered with
`register_speculative_method`.
"""

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, ClassVar, final, get_args

from vllm.logger import init_logger
from vllm.utils.import_utils import resolve_obj_by_qualname

logger = init_logger(__name__)

# vllm.config imports this module, so it imports vllm.config lazily.
if TYPE_CHECKING:
    from transformers import PreTrainedConfig

    from vllm.config import ModelConfig, ParallelConfig, SpeculativeConfig

_PKG = "vllm.v1.worker.gpu.spec_decode"


class SpeculatorConfig:
    """Configuration of a kind of speculator.

    The defaults describe a speculator without a draft checkpoint or special
    requirements. A custom speculator can subclass this, or the config of the
    built-in speculator it behaves like (overriding `speculator_class`), whose
    setup and behavior it then inherits.
    """

    # For in-tree speculators, the `SpeculativeConfig.method` that enables it.
    # For out-of-tree custom speculators, the method of the built-in one it subclasses.
    base_method: ClassVar[str | None] = None
    # Fully-qualified name of the V2 `BaseSpeculator` subclass, if any.
    speculator_class: ClassVar[str | None] = None
    # Method-specific `SpeculativeConfig` options that this speculator accepts
    # (e.g. "speculator_options" for a custom speculator's own options).
    supported_options: ClassVar[frozenset[str]] = frozenset()

    # Uses the target model's hidden states (EAGLE or EAGLE3-style).
    uses_target_hidden_states: ClassVar[bool] = False
    # The drafter's own KV at a position depends on the tokens it reads ahead.
    draft_kv_depends_on_lookahead: ClassVar[bool] = False
    # Drafts in its own workspace lane.
    uses_separate_workspace_lane: ClassVar[bool] = False
    # For performance, prefers requests' full token history on the GPU instead of
    # UVA memory (e.g. ngram).
    prefer_dense_token_history: ClassVar[bool] = False
    # Proposes draft tokens (unlike e.g. hidden state extraction).
    proposes_draft_tokens: ClassVar[bool] = True
    adaptive_verification_uses_draft_logits: ClassVar[bool] = True
    # Generates all draft tokens in one forward pass (e.g. DFlash).
    parallel_drafting: ClassVar[bool] = False
    # The draft model has its own vocabulary, which must match the target's.
    draft_has_own_vocab: ClassVar[bool] = False
    # Runs the draft steps after the first as one-token decodes, with FULL graphs.
    one_token_draft_decodes: ClassVar[bool] = False

    supports_watermarking: ClassVar[bool] = False
    # Its speculator drafts trees (`BaseSpeculator.spec_tree_parents`).
    drafts_trees: ClassVar[bool] = False
    # Prefill context parallelism.
    supports_pcp: ClassVar[bool] = False
    # Its context KV is projected from the target's hidden states, so it supports
    # `prefill_context_kv_only` and drafts read only its sliding-window tail.
    projects_context_kv: ClassVar[bool] = False

    # --- SpeculativeConfig setup ---

    @classmethod
    def matches(cls, spec: "SpeculativeConfig") -> bool:
        """Whether the draft checkpoint is for this speculator, other than by
        its model's declaration (e.g. by name). Used to detect the method."""
        return False

    @classmethod
    def specialize(cls, spec: "SpeculativeConfig") -> type["SpeculatorConfig"]:
        """This config, or a more specific subclass for the settings."""
        return cls

    @classmethod
    def default_model(cls, spec: "SpeculativeConfig") -> str | None:
        """The `model` to use when it isn't given."""
        return cls.base_method

    @classmethod
    def configure(cls, spec: "SpeculativeConfig") -> None:
        """Set up the draft model config (and related options)."""
        spec.prompt_lookup_max = 0
        spec.prompt_lookup_min = 0
        # No draft model; the target's config provides the vocab size etc.
        spec.draft_model_config = spec.target_model_config
        spec.draft_parallel_config = spec.target_parallel_config

    @classmethod
    def apply_options(cls, spec: "SpeculativeConfig") -> None:
        """Apply method-specific options to the draft model config."""
        return

    @classmethod
    def supports_draft_eplb(cls, draft_model_config: "ModelConfig") -> bool:
        """Whether the draft model's experts can be balanced by EPLB."""
        return False

    @classmethod
    def verify_draft_eplb(cls, spec: "SpeculativeConfig") -> int | None:
        """Validate draft EPLB with the target's, for a draft that supports it.
        Returns the draft's routed expert count if its model config's isn't."""
        return None

    # --- Behavior ---

    def __init__(self, spec_config: "SpeculativeConfig"):
        # Read lazily, since the spec config may still be updated.
        self.spec_config = spec_config

    @property
    @final
    def num_speculative_tokens(self) -> int:
        return self.spec_config.num_speculative_tokens

    @property
    @final
    def num_scheduled_spec_tokens(self) -> int:
        """Spec tokens scheduled per step: `num_speculative_tokens`, or 0 with
        `prefill_context_kv_only`."""
        if self.spec_config.prefill_context_kv_only:
            return 0
        return self.num_speculative_tokens

    @property
    def uses_aux_hidden_states(self) -> bool:
        """Whether the target must also output intermediate hidden states."""
        return False

    @property
    def num_lookahead_tokens(self) -> int:
        """See `VllmConfig.num_lookahead_tokens`."""
        return 0

    @property
    def max_model_len(self) -> int | None:
        """The longest sequence the speculator can draft for, or None if
        unlimited. A smaller limit lowers overall max_model_len."""
        return None

    def max_num_target_forward_tokens(
        self, max_num_batched_tokens: int, max_num_seqs: int
    ) -> int:
        """The most tokens one target model forward runs, which bounds the
        compile ranges: more than max_num_batched_tokens when the speculator
        runs rows of its own through the target."""
        return max_num_batched_tokens

    @property
    def num_prefill_lookahead_tokens(self) -> int:
        """See `VllmConfig.num_prefill_lookahead_tokens`."""
        # Hidden-state drafters read only the immediate next token.
        return 1 if self.uses_target_hidden_states else 0

    @property
    @final
    def num_hash_lookahead_tokens(self) -> int:
        """Next tokens the drafter's own KV at a position depends on, which
        prefix-cache block hashes must cover."""
        if self.draft_kv_depends_on_lookahead:
            return self.num_prefill_lookahead_tokens
        return 0

    @property
    def max_num_new_slots_for_drafting(self) -> int:
        """See `SpeculativeConfig.max_num_new_slots_for_drafting`."""
        return 0

    def max_num_draft_seqs(self, max_num_batched_tokens: int) -> int | None:
        """The most requests the draft forward pass fits in
        max_num_batched_tokens, which limits max_num_active_seqs, or None if
        unlimited (e.g. when it's sized by the target's scheduled tokens)."""
        return None

    def hash_factors(self) -> list[Any]:
        """Extra factors of `SpeculativeConfig.compile_factors`."""
        return []

    def pcp_unsupported_reason(self, parallel_config: "ParallelConfig") -> str | None:
        """Why prefill context parallelism can't be used, or None."""
        if self.supports_pcp:
            return None
        return f"MRV2 PCP does not support {type(self).__name__}."


class DraftModelSpeculatorConfig(SpeculatorConfig):
    """A speculator whose draft model is loaded from the `model` checkpoint."""

    supported_options = frozenset({"draft_temperature_scale"})

    # The draft model takes the target's positions, so its
    # max_position_embeddings is raised to the target's max_model_len where its
    # RoPE type allows.
    shares_target_positions: ClassVar[bool] = True

    @property
    def max_model_len(self) -> int | None:
        from vllm.config.speculative import (
            _rope_only_sizes_cache,
            _yarn_cache_positions,
        )

        draft = self.spec_config.draft_model_config
        if draft is None:
            return None
        if self.shares_target_positions:
            if _rope_only_sizes_cache(draft.hf_text_config):
                # Its max_position_embeddings was raised to the target's.
                return None
            if (positions := _yarn_cache_positions(draft.hf_text_config)) is not None:
                return positions
        return draft.max_model_len

    @classmethod
    def default_model(cls, spec: "SpeculativeConfig") -> str | None:
        """Overridden by drafts whose checkpoint the target implies (e.g.
        MTP), which may then also give `num_speculative_tokens`."""
        if spec.num_speculative_tokens is None:
            return None
        method = spec.method
        if method and (draft := spec.get_subfolder_checkpoint(method, required=False)):
            return draft
        raise ValueError(
            "num_speculative_tokens was provided but without speculative model."
        )

    @classmethod
    def configure(cls, spec: "SpeculativeConfig") -> None:
        from vllm.config import ModelConfig, SpeculativeConfig

        spec.prompt_lookup_max = 0
        spec.prompt_lookup_min = 0
        if spec.model is None:
            return

        target = spec.target_model_config
        draft_hf_overrides = cls.draft_hf_overrides(spec)
        spec.draft_model_config = ModelConfig(
            model=spec.model,
            runner="draft",
            tokenizer=target.tokenizer,
            tokenizer_mode=target.tokenizer_mode,
            trust_remote_code=target.trust_remote_code,
            allowed_local_media_path=target.allowed_local_media_path,
            allowed_media_domains=target.allowed_media_domains,
            dtype=target.dtype,
            seed=target.seed,
            revision=spec.revision,
            code_revision=spec.code_revision,
            tokenizer_revision=target.tokenizer_revision,
            max_model_len=spec.max_model_len,  # type: ignore[arg-type]
            allow_long_max_model_len=target.allow_long_max_model_len,
            spec_target_max_model_len=target.max_model_len,
            quantization=spec.quantization,
            quantization_config=cls.draft_quantization_config(spec),
            enforce_eager=target.enforce_eager,
            max_logprobs=target.max_logprobs,
            hf_overrides=draft_hf_overrides,
            config_format=target.config_format,
        )

        config_cls = _resolve_checkpoint_config_class(spec, cls)
        if spec.method is None:
            spec.method = config_cls.base_method  # type: ignore[assignment]

        if config_cls.shares_target_positions:
            SpeculativeConfig._maybe_override_draft_max_position_embeddings(
                spec.draft_model_config.hf_text_config, target.max_model_len
            )
        config_cls.adapt_draft_model_config(spec)
        config_cls.resolve_num_speculative_tokens(spec)
        if spec.num_speculative_tokens is None:
            raise ValueError(
                "A speculative model was provided, but "
                "`num_speculative_tokens` was not provided"
            )

        spec.draft_tensor_parallel_size = SpeculativeConfig._verify_and_get_draft_tp(
            spec.target_parallel_config, spec.draft_tensor_parallel_size
        )
        if spec.draft_decode_context_parallel_size is None:
            spec.draft_decode_context_parallel_size = (
                config_cls.default_draft_decode_context_parallel_size(spec)
            )
        spec.draft_decode_context_parallel_size = (
            SpeculativeConfig._verify_and_get_draft_dcp(
                spec.target_parallel_config, spec.draft_decode_context_parallel_size
            )
        )
        prev_draft_max_model_len = spec.draft_model_config.max_model_len
        draft_max_model_len = prev_draft_max_model_len
        # Size draft layers (e.g. the sparse indexer's logits and top-k
        # buffers) for every position max_model_len lets the draft take.
        if config_cls.shares_target_positions:
            draft_max_model_len = config_cls(spec).max_model_len or target.max_model_len
        spec.draft_model_config.max_model_len = (
            SpeculativeConfig._maybe_override_draft_max_model_len(
                spec.max_model_len,
                draft_max_model_len,
                target.max_model_len,
            )
        )
        if (
            spec.max_model_len is None
            and spec.draft_model_config.max_model_len > prev_draft_max_model_len
        ):
            logger.info(
                "Overriding draft model max model len from %d to %d",
                prev_draft_max_model_len,
                spec.draft_model_config.max_model_len,
            )
        # From the final draft config, so EP agrees with its expert count.
        spec.draft_parallel_config = SpeculativeConfig.create_draft_parallel_config(
            spec.target_parallel_config,
            spec.draft_tensor_parallel_size,
            draft_model_config=spec.draft_model_config,
        )

    @classmethod
    def draft_hf_overrides(
        cls, spec: "SpeculativeConfig"
    ) -> Callable[["PreTrainedConfig"], "PreTrainedConfig"]:
        """Build the picklable transform applied before draft architecture parsing."""
        from vllm.config import SpeculativeConfig

        return SpeculativeConfig.compose_draft_hf_overrides(
            spec.target_model_config.hf_overrides,
            cls.transformers_backend_hf_overrides(spec),
        )

    @classmethod
    def transformers_backend_hf_overrides(
        cls, spec: "SpeculativeConfig"
    ) -> dict[str, Any] | None:
        """HF config updates for a draft built by the Transformers modeling
        backend, which replace the usual draft config rewrites, or None."""
        return None

    @classmethod
    def draft_quantization_config(cls, spec: "SpeculativeConfig") -> Any:
        """`--quantization-config` for the draft `ModelConfig`. Overridden by
        drafts that ship inside the target checkpoint."""
        return None

    @classmethod
    def adapt_draft_model_config(cls, spec: "SpeculativeConfig") -> None:
        return

    @classmethod
    def default_draft_decode_context_parallel_size(
        cls, spec: "SpeculativeConfig"
    ) -> int:
        """The draft's DCP when `draft_decode_context_parallel_size` is unset."""
        return spec.target_parallel_config.decode_context_parallel_size

    @classmethod
    def resolve_num_speculative_tokens(cls, spec: "SpeculativeConfig") -> None:
        """Default or validate `num_speculative_tokens` from the checkpoint."""
        n_predict = getattr(spec.draft_model_config.hf_config, "n_predict", None)
        if n_predict is None:
            return
        if spec.num_speculative_tokens is None:
            # Default to max value defined in draft model config.
            spec.num_speculative_tokens = n_predict
        elif (
            spec.num_speculative_tokens > n_predict
            and spec.num_speculative_tokens % n_predict != 0
        ):
            # Ensure divisibility for MTP module reuse.
            raise ValueError(
                f"num_speculative_tokens:{spec.num_speculative_tokens}"
                f" must be divisible by {n_predict=}"
            )


def _builtin(module: str, name: str) -> str:
    return f"{_PKG}.{module}.{name}"


_CONFIG_BY_METHOD: dict[str, str] = {
    "extract_hidden_states": _builtin(
        "extract_hidden_states_config", "ExtractHiddenStatesSpeculatorConfig"
    ),
    "draft_model": _builtin("standalone_ar.config", "StandaloneARSpeculatorConfig"),
    "ngram": _builtin("ngram.config", "NgramSpeculatorConfig"),
    "ngram_gpu": _builtin("ngram.config", "NgramGPUSpeculatorConfig"),
    "suffix": _builtin("suffix.config", "SuffixSpeculatorConfig"),
    "eagle": _builtin("eagle.config", "EagleSpeculatorConfig"),
    "eagle3": _builtin("eagle.config", "Eagle3SpeculatorConfig"),
    "mtp": _builtin("mtp.config", "MTPSpeculatorConfig"),
    "dflash": _builtin("dflash.config", "DFlashSpeculatorConfig"),
    "dspark": _builtin("dspark.config", "DSparkSpeculatorConfig"),
    "dfly": _builtin("dfly.config", "DFlySpeculatorConfig"),
    "single_forward": _builtin(
        "single_forward.config", "SingleForwardSpeculatorConfig"
    ),
    "double_forward": _builtin(
        "single_forward.config", "DoubleForwardSpeculatorConfig"
    ),
}

# Combined checkpoints need a model-specific transform before the draft's
# architecture can be inspected. Keys use the target's text model type.
_CONFIG_BY_TARGET_MODEL_TYPE: dict[str, dict[str, str]] = {
    "dflash": {
        # Inkling 2 Small's text config keeps the class's model type; Mini's
        # checkpoint names its own.
        "inkling2_model": (
            "vllm.models.inkling2.speculator_config.Inkling2DFlash2SpeculatorConfig"
        ),
        "inkling2_loop_text": (
            "vllm.models.inkling2.speculator_config.Inkling2DFlash2SpeculatorConfig"
        ),
    },
    "dfly": {
        "hy_v4": "vllm.models.hy_v4.dfly_config.HYV4DFlySpeculatorConfig",
        "hy_v4_flash": (
            "vllm.models.hy_v4_flash.dfly_config.HYV4FlashDFlySpeculatorConfig"
        ),
    },
}

# Custom speculative methods' configs (or their qualified names), by name.
_CUSTOM_CONFIGS: dict[str, "type[SpeculatorConfig] | str"] = {}


def register_speculative_method(
    name: str, config_cls: "type[SpeculatorConfig] | str"
) -> None:
    """Register a custom speculative method, used with `method=name`.

    `config_cls` is its `SpeculatorConfig` subclass, or its qualified name to
    import it lazily. Register it from a vLLM general plugin, so that it's
    registered in every process. This is an experimental interface that may
    change between releases.
    """
    from vllm.config.speculative import SpeculativeMethod

    if name in get_args(SpeculativeMethod) or name in _CONFIG_BY_METHOD:
        raise ValueError(f"'{name}' is a built-in speculative method.")
    if name in _CUSTOM_CONFIGS and _CUSTOM_CONFIGS[name] != config_cls:
        raise ValueError(f"Speculative method '{name}' is already registered.")
    _CUSTOM_CONFIGS[name] = config_cls


def registered_speculative_methods() -> list[str]:
    """The names of the registered custom speculative methods."""
    return sorted(_CUSTOM_CONFIGS)


def get_custom_speculator_config_class(
    method: str | None,
) -> type[SpeculatorConfig] | None:
    """The config of a registered custom speculative method, or None."""
    if method not in _CUSTOM_CONFIGS:
        return None
    config_cls = _CUSTOM_CONFIGS[method]
    if isinstance(config_cls, str):
        config_cls = resolve_obj_by_qualname(config_cls)
    if not (isinstance(config_cls, type) and issubclass(config_cls, SpeculatorConfig)):
        raise TypeError(
            f"The config of speculative method '{method}' must be a subclass of "
            f"{SpeculatorConfig.__module__}.{SpeculatorConfig.__qualname__}."
        )
    if config_cls.speculator_class is None:
        raise ValueError(
            f"The config of speculative method '{method}' must set speculator_class."
        )
    return config_cls


def get_method_config_class(spec_config: "SpeculativeConfig") -> type[SpeculatorConfig]:
    """Select method and target-family configuration before loading the draft."""
    if spec_config.custom_method is not None:
        custom_cls = get_custom_speculator_config_class(spec_config.custom_method)
        assert custom_cls is not None
        return custom_cls
    method = spec_config.method
    if method is None:
        # Not configured: a draft model, unless the checkpoint shows otherwise.
        method = "draft_model"
    if method not in _CONFIG_BY_METHOD:
        raise ValueError(f"Unsupported speculative method: '{method}'")
    config_cls = resolve_obj_by_qualname(_CONFIG_BY_METHOD[method])
    target_config_cls = _get_target_config_class(spec_config, method)
    if target_config_cls is None:
        return config_cls
    if not (
        isinstance(target_config_cls, type)
        and issubclass(target_config_cls, SpeculatorConfig)
        and issubclass(target_config_cls, config_cls)
        and target_config_cls.base_method == method
    ):
        raise TypeError(
            f"Target config {target_config_cls!r} must specialize method {method!r}"
        )
    return target_config_cls


def _get_target_config_class(spec_config: "SpeculativeConfig", method: str) -> Any:
    """The target family's config for `method`, if it has one."""
    target_configs = _CONFIG_BY_TARGET_MODEL_TYPE.get(method)
    if target_configs is None:
        return None
    target = getattr(spec_config, "target_model_config", None)
    if target is None:
        return None
    qualname = target_configs.get(target.hf_text_config.model_type)
    return None if qualname is None else resolve_obj_by_qualname(qualname)


def get_speculator_config_class(
    spec_config: "SpeculativeConfig",
) -> type[SpeculatorConfig]:
    """The config class for a set-up spec config."""
    config_cls = get_method_config_class(spec_config)
    if spec_config.custom_method is not None:
        return config_cls
    declared_cls = _get_draft_declared_config_class(spec_config)
    if declared_cls is not None and issubclass(declared_cls, config_cls):
        return declared_cls
    return config_cls.specialize(spec_config)


def _get_draft_declared_config_class(
    spec_config: "SpeculativeConfig",
) -> type[SpeculatorConfig] | None:
    """The config declared by the draft model (see `SpeculativeDraftModel`)."""
    draft = spec_config.draft_model_config
    qualname = getattr(draft, "speculator_config_class", None)
    return resolve_obj_by_qualname(qualname) if qualname is not None else None


# Methods detected by `matches` (in order) if the draft model declares none.
_CHECKPOINT_DETECTION_ORDER = ("eagle", "eagle3", "dflash", "dspark", "mtp")


def _resolve_checkpoint_config_class(
    spec_config: "SpeculativeConfig",
    configured_cls: type[DraftModelSpeculatorConfig],
) -> type[DraftModelSpeculatorConfig]:
    """The built-in config for the draft checkpoint: detected if no method is
    configured, else the configured one, checked against the speculator the
    draft model declares (if any).
    """
    declared_cls = _get_draft_declared_config_class(spec_config)
    if spec_config.method is not None:
        if declared_cls is not None and declared_cls.base_method != spec_config.method:
            draft = spec_config.draft_model_config
            declared = declared_cls.base_method
            requested = spec_config.custom_method or spec_config.method
            raise ValueError(
                f"speculative_config requested method={requested!r}, but "
                f"the draft model {draft.model!r} is a {declared!r} checkpoint "
                f"(model_type={getattr(draft.hf_config, 'model_type', None)!r}, "
                f"architectures={getattr(draft, 'architectures', None)}). Pass a "
                f"matching method or a matching draft checkpoint. Use "
                f"method={declared!r} if that is what you intended."
            )
        return configured_cls
    if spec_config.custom_method is not None:
        # Not based on a built-in speculator, so there's nothing to check.
        return configured_cls

    if declared_cls is not None:
        assert issubclass(declared_cls, DraftModelSpeculatorConfig)
        # Detected from the draft: the target family may specialize it.
        assert declared_cls.base_method is not None
        target_cls = _get_target_config_class(spec_config, declared_cls.base_method)
        if (
            isinstance(target_cls, type)
            and issubclass(target_cls, declared_cls)
            and target_cls.base_method == declared_cls.base_method
        ):
            return target_cls
        return declared_cls
    for method in _CHECKPOINT_DETECTION_ORDER:
        config_cls = resolve_obj_by_qualname(_CONFIG_BY_METHOD[method])
        if config_cls.matches(spec_config):
            return config_cls
    return configured_cls
