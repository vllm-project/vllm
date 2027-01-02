# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import weakref
from bisect import bisect_right
from collections.abc import (
    AsyncGenerator,
    Callable,
    Hashable,
    Iterator,
    Mapping,
    MutableSequence,
    Sequence,
)
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from operator import attrgetter
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Literal,
    Protocol,
    Self,
    TypeAlias,
    overload,
    runtime_checkable,
)

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor
from transformers.models.whisper.tokenization_whisper import LANGUAGES
from typing_extensions import TypeIs

from vllm.logger import init_logger
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.models.interfaces_base import VllmModel
from vllm.utils.collection_utils import common_prefix
from vllm.utils.func_utils import supports_kw

if TYPE_CHECKING:
    from vllm.config import (
        ModelConfig,
        SpeechToTextConfig,
        SpeechToTextParams,
        VllmConfig,
    )
    from vllm.config.multimodal import VideoPruningMethod
    from vllm.inputs import PromptType, TokensPrompt
    from vllm.lora.model_manager import LoRAModelManager
    from vllm.model_executor.layers.fused_moe import MoERunner
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.mamba.mamba_utils import (
        MambaStateCopyFunc,
        MambaStateCopyFuncsByType,
    )
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
    from vllm.model_executor.models.utils import WeightsMapper
    from vllm.multimodal.inputs import (
        MultiModalFeatureSpec,
        MultiModalKwargsItem,
        PlaceholderRange,
    )
    from vllm.multimodal.registry import _ProcessorFactories
    from vllm.sequence import IntermediateTensors
    from vllm.tasks import ScoreType
    from vllm.tokenizers import TokenizerLike
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
    from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheLayerConfig
    from vllm.v1.worker.encoder_cudagraph_defs import (
        EncoderCudaGraphCaptureInputs,
        EncoderCudaGraphConfig,
        EncoderCudaGraphReplayBuffers,
        EncoderItemSpec,
    )
    from vllm.v1.worker.gpu.spec_decode.speculator_config import SpeculatorConfig

logger = init_logger(__name__)

MultiModalEmbeddings: TypeAlias = list[Tensor] | Tensor | tuple[Tensor, ...]
"""
The output embeddings must be one of the following formats:

- A list or tuple of 2D tensors, where each tensor corresponds to
    each input multimodal data item (e.g, image).
- A single 3D tensor, with the batch dimension grouping the 2D tensors.
"""

MambaStateShapes: TypeAlias = (
    tuple[tuple[int, int]]
    | tuple[tuple[int, int, int]]
    | tuple[tuple[int, int], tuple[int, int]]
    | tuple[tuple[int, int], tuple[int, int, int]]
    | tuple[
        tuple[int, int],
        tuple[int, int, int],
        tuple[int, int, int],
        tuple[int, int, int],
    ]
    | tuple[
        tuple[int, int],
        tuple[int, int, int],
        tuple[int, int, int],
        tuple[int, int, int],
        tuple[int, int],
        tuple[int],
    ]
    # Mamba2 with an 8-bit SSM state scale page and/or ReplaySSM rings.
    | tuple[tuple[int, ...], ...]
)


@dataclass(frozen=True, slots=True)
class DiarizedTranscriptionSegment:
    """A timestamped, speaker-attributed segment produced by an ASR model."""

    start: float
    end: float
    speaker: str
    text: str


class StreamingTranscriptionPostProcessor:
    """Stateful streaming post-processor for transcription deltas."""

    def process_delta(self, text_delta: str, finished: bool) -> str:
        return text_delta


class StreamingDiarizedTranscriptParser:
    """Stateful parser for streamed `diarized_json` output.

    This default parses the output once generation has finished.
    """

    def __init__(
        self, model_cls: type["SupportsTranscription"], model_config: "ModelConfig"
    ) -> None:
        self.model_cls = model_cls
        self.model_config = model_config
        self._text_parts: list[str] = []

    def process_delta(
        self, text_delta: str, finished: bool
    ) -> Iterator[DiarizedTranscriptionSegment]:
        """Yield the segments that this raw decoded delta completes.

        Raises:
            ValueError: If the output is not a valid diarized transcript.

        """
        if text_delta:
            self._text_parts.append(text_delta)
        if not finished:
            return
        text = "".join(self._text_parts)
        self._text_parts.clear()
        segments = self.model_cls.parse_diarized_transcript(text, self.model_config)
        if not segments:
            raise ValueError("Model output did not contain a valid diarized transcript")
        yield from segments


def _require_is_multimodal(is_multimodal: Tensor | None) -> Tensor:
    """A helper function to be used in the context of
    [vllm.model_executor.models.interfaces.SupportsMultiModal.embed_input_ids][]
    to provide a better error message.
    """
    if is_multimodal is None:
        raise ValueError(
            "`embed_input_ids` now requires `is_multimodal` arg, "
            "please update your model runner according to "
            "https://github.com/vllm-project/vllm/pull/16229."
        )

    return is_multimodal


# Cache results of `SupportsMultiModal.get_language_model`
_language_model_by_module: "weakref.WeakKeyDictionary[nn.Module, VllmModel]" = (
    weakref.WeakKeyDictionary()
)


def _is_language_model(model: object) -> TypeIs[VllmModel]:
    # Text towers can use config/position_ids signatures and omit loader hooks.
    return callable(getattr(model, "embed_input_ids", None)) and callable(
        getattr(model, "forward", None)
    )


@runtime_checkable
class SupportsMultiModalEmbeddings(Protocol):
    """The interface for models that can merge external multimodal embeddings."""

    supports_multimodal_embeddings: ClassVar[Literal[True]] = True

    @overload
    def embed_input_ids(
        self,
        input_ids: Tensor,
        multimodal_embeddings: None = None,
        *,
        is_multimodal: Tensor | None = None,
    ) -> Tensor: ...

    @overload
    def embed_input_ids(
        self,
        input_ids: Tensor,
        multimodal_embeddings: MultiModalEmbeddings,
        *,
        is_multimodal: Tensor,
    ) -> Tensor: ...


@runtime_checkable
class SupportsMultiModal(SupportsMultiModalEmbeddings, Protocol):
    """The interface required for all multi-modal models."""

    supports_multimodal: ClassVar[Literal[True]] = True
    """
    A flag that indicates this model supports multi-modal inputs.

    Note:
        There is no need to redefine this flag if this class is in the
        MRO of your model class.
    """

    supports_multimodal_raw_input_only: ClassVar[bool] = False
    """
    A flag that indicates this model supports multi-modal inputs and processes
    them in their raw form and not embeddings.
    """

    supports_encoder_tp_data: ClassVar[bool] = False
    """
    A flag that indicates whether this model supports
    `multimodal_config.mm_encoder_tp_mode="data"`.
    """

    supports_mm_device_do_normalize: ClassVar[bool] = False
    """
    A flag that indicates whether this model supports
    `multimodal_config.mm_device_do_normalize`.
    """

    supports_tower_connector_lora: ClassVar[bool] = False
    """
    A flag that indicates whether this model supports
    `lora_config.enable_tower_connector_lora`.
    """

    requires_raw_input_tokens: ClassVar[bool] = False
    """
    A flag that indicates this model processes input id tokens
    in their raw form and not input embeddings.
    """

    _processor_factory: ClassVar["_ProcessorFactories"]
    """
    Set internally by `MultiModalRegistry.register_processor`.
    """

    _language_model_names: tuple[str, ...] = ()
    """
    Set internally by `_mark_language_model`.
    """

    _tower_model_names: tuple[str, ...] = ()
    """
    Set internally by `_mark_tower_model`.
    """

    _has_oov_mm_tokens: bool = False
    """
    In general, this should be set at init time by invoking
    `configure_mm_token_handling` models & passing all potentially
    OOV multimodal tokens.
    """

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        """Get the placeholder text for the `i`th `modality` item in the prompt."""
        ...

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        """Returns multimodal embeddings generated from multimodal kwargs
        to be merged with text embeddings.

        Note:
            The returned multimodal embeddings must be in the same order as
            the appearances of their corresponding multimodal data item in the
            input prompt.

        """
        ...

    def configure_mm_token_handling(self, vocab_size: int, mm_token_ids: list[int]):
        """Check if any multimodal tokens are out of vocabulary. If so, we will
        explicitly mask all multimodal tokens out when computing text embeddings,
        since the multimodal embeddings will be scattered over the results.
        """
        self._has_oov_mm_tokens = any(tok_id >= vocab_size for tok_id in mm_token_ids)
        logger.info(
            "Contains out of vocabulary multimodal tokens? %s",
            self._has_oov_mm_tokens,
        )

    def get_language_model(self) -> "VllmModel":
        """Returns the underlying language model used for text generation.

        This is typically the `torch.nn.Module` instance responsible for
        processing the merged multimodal embeddings and producing hidden states

        Returns:
            torch.nn.Module: The core language model component.

        """
        # Cached
        assert isinstance(self, nn.Module)
        self_module = self
        if self_module in _language_model_by_module:
            return _language_model_by_module[self_module]

        if self._language_model_names:
            mod = self_module
            for attr in common_prefix(
                [name.split(".") for name in self._language_model_names]
            ):
                if attr:
                    mod = getattr(mod, attr)

            candidate: object = mod
            if candidate is not self_module and _is_language_model(candidate):
                _language_model_by_module[self_module] = candidate
                return candidate

        # Fallback
        for mod in self_module.children():
            candidate = mod
            if _is_language_model(candidate):
                _language_model_by_module[self_module] = candidate
                return candidate

        raise NotImplementedError(
            f"No language model found in {type(self).__name__}! "
            "You should initialize it via `_mark_language_model`, "
            "and make sure `embed_input_ids` is implemented."
        )

    @contextmanager
    def _mark_language_model(
        self,
        vllm_config: "VllmConfig",
        *,
        targets: type[nn.Module] | tuple[type[nn.Module], ...] | None = None,
    ):
        """Mark each child module that was assigned to this model during this context
        as a language model component.

        Language model components are automatically skipped in `--mm-encoder-only`
        mode.

        If `targets` is set, instead include descendants that are an instance
        of `targets`, even if they aren't direct children.
        """
        from .utils import StageMissingLayer, collect_children, no_init_weights

        mm_config = vllm_config.model_config.get_multimodal_config()

        with collect_children(self, targets=targets) as children_names:  # noqa: SIM117
            with (
                no_init_weights(
                    self,
                    lambda mod: StageMissingLayer("language_model", mod),
                    targets=targets,
                )
                if mm_config.mm_encoder_only
                else nullcontext()
            ):
                yield

        self._language_model_names = tuple(children_names)

    @contextmanager
    def _mark_tower_model(
        self,
        vllm_config: "VllmConfig",
        modalities: set[str] | str,
        *,
        targets: type[nn.Module] | tuple[type[nn.Module], ...] | None = None,
        auto_offload: bool = True,
    ):
        """Mark each child module that was assigned to this model during this context
        as a tower model component.

        Tower model components are automatically skipped when `--limit-mm-per-prompt`
        is set to zero for all of their modalities, and on pipeline stages after the
        first, since encoders run on the first stage only.

        Args:
            vllm_config: The vLLM config, used to read the per-modality limits.
            modalities: The modalities the marked components encode.
            targets: If set, mark descendants that are an instance of `targets`,
                even if they aren't direct children.
            auto_offload: Route the marked components through the active offloader
                (when it supports tower offloading) on exit, since `make_layers`
                only ever sees the decoder layer stack. Set to `False` if the caller
                offloads them itself, e.g. once they are materialised.

        """
        from vllm.distributed import get_pp_group
        from vllm.model_executor.offloader import get_offloader

        from .utils import StageMissingLayer, collect_children, no_init_weights

        if isinstance(modalities, str):
            modalities = {modalities}

        if modalities == {"image", "video"}:
            stage_name = "vision_tower"
        else:
            stage_name = "_".join([*modalities, "tower"])

        mm_config = vllm_config.model_config.get_multimodal_config()

        with collect_children(self, targets=targets) as children_names:  # noqa: SIM117
            with (
                no_init_weights(
                    self,
                    lambda mod: StageMissingLayer(stage_name, mod),
                    targets=targets,
                )
                if all(mm_config.get_limit_per_prompt(m) == 0 for m in modalities)
                or not get_pp_group().is_first_rank
                else nullcontext()
            ):
                yield

        self._tower_model_names += tuple(children_names)

        # Towers are constructed directly, so `make_layers` never routes them
        # through the offloader. Do it here, at the same construction stage,
        # so offloaded tower weights are never allocated on the device.
        offloader = get_offloader()
        if auto_offload and offloader.supports_tower_offload:
            for name in children_names:
                modules = (module for module in [attrgetter(name)(self)])
                offloader.wrap_modules(modules, prefix=name)

    @contextmanager
    def _mark_composite_model(
        self,
        vllm_config: "VllmConfig",
        *,
        language_targets: type[nn.Module] | tuple[type[nn.Module], ...],
        tower_targets: dict[str, type[nn.Module] | tuple[type[nn.Module], ...]],
    ):
        """Composite wrapper over `_mark_language_model` and
        `_mark_tower_model` by modality.
        """
        with ExitStack() as stack:
            stack.enter_context(
                self._mark_language_model(
                    vllm_config,
                    targets=language_targets,
                )
            )

            for modality, modality_targets in tower_targets.items():
                stack.enter_context(
                    self._mark_tower_model(
                        vllm_config,
                        modality,
                        targets=modality_targets,
                    )
                )

            yield

    def get_mm_lora_token_counts(
        self,
        *,
        modality: str,
        mm_kwargs: "MultiModalKwargsItem | None",
        num_mm_embeds: int,
    ) -> tuple[int, int | None]:
        """Return `(tower_tokens, connector_tokens)` for multimodal LoRA mappings.

        MM LoRA uses these counts to build adapter mappings for the tower and
        connector forwards. Models with multiple modalities can override this
        when each modality has different encoder padding or pooling behavior.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement get_mm_lora_token_counts "
            "to support tower/connector LoRA."
        )

    def _embed_text_input_ids(
        self,
        input_ids: Tensor,
        embed_input_ids: Callable[[Tensor], Tensor],
        *,
        is_multimodal: Tensor | None,
    ) -> Tensor:
        if is_multimodal is not None and self._has_oov_mm_tokens:
            # Force all input IDs to be in vocab; we do this instead of squeezing
            # to ensure that any external configuration requiring offset tracking,
            # e.g., LoRA, are applied correctly regardless of whether or not
            # we have multimodal tokens.
            in_vocab_ids = input_ids.masked_fill(
                is_multimodal.to(device=input_ids.device, non_blocking=True), 0
            )
            return embed_input_ids(in_vocab_ids)

        return embed_input_ids(input_ids)

    @overload
    def embed_input_ids(
        self,
        input_ids: Tensor,
        multimodal_embeddings: None = None,
        *,
        is_multimodal: Tensor | None = None,
    ) -> Tensor: ...

    @overload
    def embed_input_ids(
        self,
        input_ids: Tensor,
        multimodal_embeddings: MultiModalEmbeddings,
        *,
        is_multimodal: Tensor,
    ) -> Tensor: ...

    def embed_input_ids(
        self,
        input_ids: Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: Tensor | None = None,
    ) -> Tensor:
        """Apply token embeddings to `input_ids`.

        If `multimodal_embeddings` is passed, scatter them into
        `input_ids` according to the mask `is_multimodal`.

        NOTE: If this model has multimodal tokens that are of vocabulary
        (i.e., self._has_oov_mm_tokens=True), the input_ids will be copied
        and masked to 0 during the forward pass for the text embeddings.
        """
        from .utils import _merge_multimodal_embeddings

        # Get text embeddings first; multimodal embeddings will clobber
        # any invalid contents in the indices of multimodal embeddings
        # for the in vocabulary and out of vocabulary case.
        inputs_embeds = self._embed_text_input_ids(
            input_ids,
            self.get_language_model().embed_input_ids,
            is_multimodal=is_multimodal,
        )

        if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
            return inputs_embeds

        return _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=_require_is_multimodal(is_multimodal),
        )


@runtime_checkable
class SupportsMultiModalPruning(Protocol):
    """The interface required for models that support returning both input
    embeddings and positions. Model may require custom positions for dynamic
    pruning of multimodal embeddings.
    """

    supports_multimodal_pruning: ClassVar[Literal[True]] = True

    supported_video_pruning_methods: ClassVar[tuple["VideoPruningMethod", ...]] = (
        "evs",
    )
    """Video pruning methods (as reported by
    `MultiModalConfig.get_video_pruning_spec`) implemented by this model.
    Models supporting methods beyond EVS should override this."""

    def recompute_mrope_positions(
        self,
        input_ids: list[int] | torch.Tensor,
        multimodal_embeddings: Sequence[torch.Tensor],
        mrope_positions: torch.LongTensor,
        num_computed_tokens: int,
        *,
        multimodal_ranges: Sequence["PlaceholderRange"] | None = None,
    ) -> tuple[Sequence[torch.Tensor], Tensor, int]:
        """Update part of input mrope positions (starting with
        num_computed_tokens index). Original mrope_positions are computed
        for unpruned sequence and becomes incorrect once pruning occurs,
        so once we prune media tokens we should reflect this in the
        mrope_positions before we feed it to LLM.

        Args:
            input_ids: (N,) All input tokens of the prompt containing
                entire sequence. Either a host-side list or an already
                device-resident tensor.
            multimodal_embeddings: Sequence of multimodal embeddings that
                fits into the prefill chunk that is being processed.
            mrope_positions: Existing mrope positions (3, N) for entire
                sequence
            num_computed_tokens: A number of computed tokens so far.
            multimodal_ranges: Full request-local placeholder ranges, one
                per gathered embedding, including passthrough text.

        Returns:
            Tuple of (multimodal_embeddings, mrope_positions,
                mrope_position_delta).

        """
        ...


@overload
def supports_multimodal(model: type[object]) -> TypeIs[type[SupportsMultiModal]]: ...


@overload
def supports_multimodal(model: object) -> TypeIs[SupportsMultiModal]: ...


def supports_multimodal(
    model: type[object] | object,
) -> TypeIs[type[SupportsMultiModal]] | TypeIs[SupportsMultiModal]:
    return getattr(model, "supports_multimodal", False)


@overload
def supports_multimodal_embeddings(
    model: type[object],
) -> TypeIs[type[SupportsMultiModalEmbeddings]]: ...


@overload
def supports_multimodal_embeddings(
    model: object,
) -> TypeIs[SupportsMultiModalEmbeddings]: ...


def supports_multimodal_embeddings(
    model: type[object] | object,
) -> TypeIs[type[SupportsMultiModalEmbeddings]] | TypeIs[SupportsMultiModalEmbeddings]:
    return getattr(model, "supports_multimodal_embeddings", False)


def supports_multimodal_raw_input_only(model: type[object] | object) -> bool:
    return getattr(model, "supports_multimodal_raw_input_only", False)


def requires_raw_input_tokens(model: type[object] | object) -> bool:
    return getattr(model, "requires_raw_input_tokens", False)


def supports_multimodal_encoder_tp_data(model: type[object] | object) -> bool:
    return getattr(model, "supports_encoder_tp_data", False)


@overload
def supports_multimodal_pruning(
    model: type[object],
) -> TypeIs[type[SupportsMultiModalPruning]]: ...


@overload
def supports_multimodal_pruning(model: object) -> TypeIs[SupportsMultiModalPruning]: ...


def supports_multimodal_pruning(
    model: type[object] | object,
) -> TypeIs[type[SupportsMultiModalPruning]] | TypeIs[SupportsMultiModalPruning]:
    return getattr(model, "supports_multimodal_pruning", False)


@runtime_checkable
class SupportsScoreTemplate(Protocol):
    """The interface required for all models that support score template."""

    supports_score_template: ClassVar[Literal[True]] = True
    """
    A flag that indicates this model supports score template.

    Note:
        There is no need to redefine this flag if this class is in the
        MRO of your model class.
    """

    @classmethod
    def get_score_template(cls, query: str, document: str) -> str | None:
        """Generate a full prompt by populating the score template with query and document content."""  # noqa: E501
        ...

    @classmethod
    def post_process_tokens(cls, prompt: "TokensPrompt") -> None:
        """Perform architecture-specific manipulations on the input tokens."""
        ...


@overload
def supports_score_template(
    model: type[object],
) -> TypeIs[type[SupportsScoreTemplate]]: ...


@overload
def supports_score_template(model: object) -> TypeIs[SupportsScoreTemplate]: ...


def supports_score_template(
    model: type[object] | object,
) -> TypeIs[type[SupportsScoreTemplate]] | TypeIs[SupportsScoreTemplate]:
    return getattr(model, "supports_score_template", False)


@runtime_checkable
class SupportsKVCacheGrouping(Protocol):
    """The interface required for models that own their KV cache grouping.

    !!! note
        Experimental. The classmethod contract may change as model-owned
        grouping stabilizes.

    Implementing it lets a model replace the default KV cache grouping (which
    layers share a block table) while Core keeps owning placement, byte
    accounting, and admission.
    """

    @classmethod
    def get_kv_cache_groups(
        cls,
        vllm_config: "VllmConfig",
        layer_configs: dict[str, "KVCacheLayerConfig"],
    ) -> list["KVCacheGroup"]:
        """Split the model's layers into logical KV cache groups."""
        ...


@overload
def supports_kv_cache_grouping(
    model: type[object],
) -> TypeIs[type[SupportsKVCacheGrouping]]: ...


@overload
def supports_kv_cache_grouping(
    model: object,
) -> TypeIs[SupportsKVCacheGrouping]: ...


def supports_kv_cache_grouping(
    model: type[object] | object,
) -> TypeIs[type[SupportsKVCacheGrouping]] | TypeIs[SupportsKVCacheGrouping]:
    return isinstance(model, SupportsKVCacheGrouping)


@runtime_checkable
class SupportsLoRA(Protocol):
    """The interface required for all models that support LoRA."""

    supports_lora: ClassVar[Literal[True]] = True
    """
    A flag that indicates this model supports LoRA.

    Note:
        There is no need to redefine this flag if this class is in the
        MRO of your model class.
    """
    is_3d_moe_weight: ClassVar[bool] = False
    is_non_gated_moe: ClassVar[bool] = False
    # The `embedding_module` and `embedding_padding_modules`
    # are empty by default.
    embedding_modules: dict[str, str] = {}
    packed_modules_mapping: dict[str, list[str]] = {}
    # Module prefixes to skip during LoRA loading (e.g., ["mtp."] for MTP layers)
    lora_skip_prefixes: ClassVar[list[str]] = []
    lora_manager: "LoRAModelManager | None" = None


# We can't use runtime_checkable with ClassVar for issubclass checks
# so we need to treat the class as an instance and use isinstance instead
@runtime_checkable
class _SupportsLoRAType(Protocol):
    supports_lora: Literal[True]

    packed_modules_mapping: dict[str, list[str]]
    embedding_modules: dict[str, str]


@overload
def supports_lora(model: type[object]) -> TypeIs[type[SupportsLoRA]]: ...


@overload
def supports_lora(model: object) -> TypeIs[SupportsLoRA]: ...


def supports_lora(
    model: type[object] | object,
) -> TypeIs[type[SupportsLoRA]] | TypeIs[SupportsLoRA]:
    result = _supports_lora(model)

    if not result:
        lora_attrs = (
            "packed_modules_mapping",
            "embedding_modules",
        )
        missing_attrs = tuple(attr for attr in lora_attrs if not hasattr(model, attr))

        if getattr(model, "supports_lora", False):
            if missing_attrs:
                logger.warning(
                    "The model (%s) sets `supports_lora=True`, "
                    "but is missing LoRA-specific attributes: %s",
                    model,
                    missing_attrs,
                )
        else:
            if not missing_attrs:
                logger.warning(
                    "The model (%s) contains all LoRA-specific attributes, "
                    "but does not set `supports_lora=True`.",
                    model,
                )

    return result


def _supports_lora(model: type[object] | object) -> bool:
    if isinstance(model, type):
        return isinstance(model, _SupportsLoRAType)

    return isinstance(model, SupportsLoRA)


class _MakeEmptyIntermediateTensors(Protocol):
    def __call__(
        self,
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> "IntermediateTensors": ...


@runtime_checkable
class SupportsPP(Protocol):
    """The interface required for all models that support pipeline parallel."""

    supports_pp: ClassVar[Literal[True]] = True
    """
    A flag that indicates this model supports pipeline parallel.

    Note:
        There is no need to redefine this flag if this class is in the
        MRO of your model class.
    """

    make_empty_intermediate_tensors: _MakeEmptyIntermediateTensors
    """Called when PP rank > 0 for profiling purposes."""

    def forward(
        self,
        input_ids: Tensor | None,
        positions: Tensor,
        *,
        intermediate_tensors: "IntermediateTensors | None",
    ) -> "Tensor | IntermediateTensors | tuple[Tensor, list[Tensor]]":
        """On every stage except the first, accept the previous stage's
        [`IntermediateTensors`][vllm.sequence.IntermediateTensors].

        On every stage except the last, return
        [`IntermediateTensors`][vllm.sequence.IntermediateTensors] for the next stage.
        The last stage returns the final hidden states and, when requested,
        auxiliary hidden states.
        """
        ...


# We can't use runtime_checkable with ClassVar for issubclass checks
# so we need to treat the class as an instance and use isinstance instead
@runtime_checkable
class _SupportsPPType(Protocol):
    supports_pp: Literal[True]

    make_empty_intermediate_tensors: _MakeEmptyIntermediateTensors

    def forward(
        self,
        input_ids: Tensor | None,
        positions: Tensor,
        *,
        intermediate_tensors: "IntermediateTensors | None",
    ) -> "Tensor | IntermediateTensors | tuple[Tensor, list[Tensor]]": ...


@overload
def supports_pp(model: type[object]) -> TypeIs[type[SupportsPP]]: ...


@overload
def supports_pp(model: object) -> TypeIs[SupportsPP]: ...


def supports_pp(
    model: type[object] | object,
) -> bool | TypeIs[type[SupportsPP]] | TypeIs[SupportsPP]:
    supports_attributes = _supports_pp_attributes(model)
    supports_inspect = _supports_pp_inspect(model)

    if supports_attributes and not supports_inspect:
        logger.warning(
            "The model (%s) sets `supports_pp=True`, but does not accept "
            "`intermediate_tensors` in its `forward` method",
            model,
        )

    if not supports_attributes:
        pp_attrs = ("make_empty_intermediate_tensors",)
        missing_attrs = tuple(attr for attr in pp_attrs if not hasattr(model, attr))

        if getattr(model, "supports_pp", False):
            if missing_attrs:
                logger.warning(
                    "The model (%s) sets `supports_pp=True`, "
                    "but is missing PP-specific attributes: %s",
                    model,
                    missing_attrs,
                )
        else:
            if not missing_attrs:
                logger.warning(
                    "The model (%s) contains all PP-specific attributes, "
                    "but does not set `supports_pp=True`.",
                    model,
                )

    return supports_attributes and supports_inspect


def _supports_pp_attributes(model: type[object] | object) -> bool:
    if isinstance(model, type):
        return SupportsPP in model.__mro__ or isinstance(model, _SupportsPPType)

    return isinstance(model, SupportsPP)


def _supports_pp_inspect(model: type[object] | object) -> bool:
    model_forward = getattr(model, "forward", None)
    if not callable(model_forward):
        return False

    return supports_kw(model_forward, "intermediate_tensors")


@runtime_checkable
class SupportsHCSP(Protocol):
    """Support sequence-parallel HC without changing MoE parallelism."""

    supports_hc_sp: ClassVar[Literal[True]] = True


@overload
def supports_hc_sp(model: type[object]) -> TypeIs[type[SupportsHCSP]]: ...


@overload
def supports_hc_sp(model: object) -> TypeIs[SupportsHCSP]: ...


def supports_hc_sp(
    model: type[object] | object,
) -> TypeIs[type[SupportsHCSP]] | TypeIs[SupportsHCSP]:
    return getattr(model, "supports_hc_sp", False)


@runtime_checkable
class HasInnerState(Protocol):
    """The interface required for all models that has inner state."""

    has_inner_state: ClassVar[Literal[True]] = True
    """
        A flag that indicates this model has inner state.
        Models that has inner state usually need access to the scheduler_config
        for max_num_seqs, etc. True for e.g. both Mamba2 and Zamba2.
    """


@overload
def has_inner_state(model: type[object]) -> TypeIs[type[HasInnerState]]: ...


@overload
def has_inner_state(model: object) -> TypeIs[HasInnerState]: ...


def has_inner_state(
    model: type[object] | object,
) -> TypeIs[type[HasInnerState]] | TypeIs[HasInnerState]:
    return getattr(model, "has_inner_state", False)


@runtime_checkable
class IsAttentionFree(Protocol):
    """The interface required for all models like Mamba that lack attention,
    but do have state whose size is constant wrt the number of tokens."""

    is_attention_free: ClassVar[Literal[True]] = True
    """
        A flag that indicates this model has no attention.
        Used for block manager and attention backend selection.
        True for Mamba2 but not Zamba2.
    """


@overload
def is_attention_free(model: type[object]) -> TypeIs[type[IsAttentionFree]]: ...


@overload
def is_attention_free(model: object) -> TypeIs[IsAttentionFree]: ...


def is_attention_free(
    model: type[object] | object,
) -> TypeIs[type[IsAttentionFree]] | TypeIs[IsAttentionFree]:
    return getattr(model, "is_attention_free", False)


@runtime_checkable
class SupportsPersistentState(Protocol):
    """The interface for models that keep per-request state their tokens
    cannot rebuild, in a `MambaSpec` group whose manager config is not
    recomputable. Core derives its behaviour from these facts."""

    supports_persistent_state: ClassVar[Literal[True]] = True

    persistent_state_reads_positions: ClassVar[bool] = True
    """The forward reads `positions`, so compaction applies a position offset."""

    persistent_state_accepts_synthetic_warmup: ClassVar[bool] = True
    """Startup may run warmup and sizing requests through the model state."""

    persistent_state_resumable_stops: ClassVar[frozenset[str]] = frozenset({"eos"})
    """The stops at which a state stream parks or takes its next input instead
    of ending: `"eos"`, a stop-free EOS, and `"max_tokens"`, the per-turn
    `max_tokens` stop below the position limit (`max_model_len`, counting
    the positions compaction dropped). Core reads it only in the `"turn"`
    stream mode."""

    persistent_state_chunked_prefill: ClassVar[bool] = False
    """The forward gives the output and page contents of an unsplit input for
    any split of it into prefill chunks, one-token chunks included, so core
    may prefill a state request in chunks."""

    persistent_state_stream_mode: ClassVar[Literal["turn", "input_driven"]] = "turn"
    """The mode of every state request of the model. In `"turn"`, a stream ends
    each input with a resumable stop and takes the next input through
    compaction. In `"input_driven"`, a request keeps its row and takes each
    input in place, and the tokens it emits never become input: a row's state
    update and tokens depend only on the request's page and the row's input.

    An input-driven model declares `persistent_state_max_row_output_tokens`,
    has no recomputable KV cache group, does not declare
    `persistent_state_chunked_prefill`, and, if it implements
    `SupportsRealtime`, sets `realtime_feeds_output_tokens` false. Its sampler
    returns each row's failure flag in `SamplerOutput.failed`, written only by
    the work of the step that runs the row. After it reports a row failed, no
    later row of that request may commit state or emit tokens, including rows
    launched before the host learns of the failure, so the model keeps the
    failure where those rows read it on the device."""

    persistent_state_max_row_output_tokens: ClassVar[int | None] = None
    """The row bound of an input-driven model: the most tokens one row returns.
    A row returns every token the model emits for its input; a row that would
    need more reports itself failed with a count above the bound, which ends
    its request with the error code `row_bound_exceeded`."""


@overload
def supports_persistent_state(
    model: type[object],
) -> TypeIs[type[SupportsPersistentState]]: ...


@overload
def supports_persistent_state(model: object) -> TypeIs[SupportsPersistentState]: ...


def supports_persistent_state(
    model: type[object] | object,
) -> TypeIs[type[SupportsPersistentState]] | TypeIs[SupportsPersistentState]:
    return getattr(model, "supports_persistent_state", False)


@runtime_checkable
class IsHybrid(Protocol):
    """The interface required for all models like Zamba2 that have both
    attention and mamba blocks, indicates that
    hf_config has 'layers_block_type'"""

    is_hybrid: ClassVar[Literal[True]] = True
    """
        A flag that indicates this model has both mamba and attention blocks
        , also indicates that the model's hf_config has 
        'layers_block_type' """

    @classmethod
    def get_mamba_state_shape_from_config(
        cls,
        vllm_config: "VllmConfig",
    ) -> MambaStateShapes:
        """Calculate shapes for Mamba's convolutional and state caches.

        Args:
            vllm_config: vLLM config

        Returns:
            Shapes for each state cache used by the model.

        """
        ...

    @classmethod
    def get_mamba_state_copy_func(cls) -> tuple["MambaStateCopyFunc", ...]:
        """Calculate copy-function callables for each Mamba state.

        Returns:
            A tuple of MambaStateCopyFunc callables that correspond, in order,
            to the Mamba states produced by the model. Each callable accepts
            (state, block_ids, cur_block_idx, num_accepted_tokens) and returns
            a MambaCopySpec describing the memory-copy parameters for prefix
            caching.

        """
        ...

    @classmethod
    def get_mamba_state_copy_funcs(
        cls,
        mamba_types: set["MambaAttentionBackendEnum"],
    ) -> "MambaStateCopyFuncsByType":
        copy_funcs = cls.get_mamba_state_copy_func()
        return {mamba_type: copy_funcs for mamba_type in mamba_types}


@overload
def is_hybrid(model: type[object]) -> TypeIs[type[IsHybrid]]: ...


@overload
def is_hybrid(model: object) -> TypeIs[IsHybrid]: ...


def is_hybrid(
    model: type[object] | object,
) -> TypeIs[type[IsHybrid]] | TypeIs[IsHybrid]:
    return getattr(model, "is_hybrid", False)


@runtime_checkable
class MixtureOfExperts(Protocol):
    """Check if the model is a mixture of experts (MoE) model."""

    expert_weights: MutableSequence[Sequence[Tensor]]
    """
    Expert weights saved in this rank.

    The first dimension is the layer, and the second dimension is different
    parameters in the layer, e.g. up/down projection weights.
    """

    num_moe_layers: int
    """Number of MoE layers in this model."""

    num_expert_groups: int
    """Number of expert groups in this model."""

    num_logical_experts: int
    """Number of logical experts in this model."""

    num_physical_experts: int
    """Number of physical experts in this model."""

    num_local_physical_experts: int
    """Number of local physical experts in this model."""

    num_routed_experts: int
    """Number of routed experts in this model."""

    num_shared_experts: int
    """Number of shared experts in this model."""

    num_redundant_experts: int
    """Number of redundant experts in this model."""

    moe_layers: Sequence["MoERunner"]
    """List of MoE layers in this model."""

    def set_eplb_state(
        self,
        expert_load_view: Tensor,
        logical_to_physical_map: Tensor,
        logical_replica_count: Tensor,
    ) -> None:
        """Register the EPLB state in the MoE model.

        Since these are views of the actual EPLB state, any changes made by
        the EPLB algorithm are automatically reflected in the model's behavior
        without requiring additional method calls to set new states.

        You should also collect model's `expert_weights` here instead of in
        the weight loader, since after initial weight loading, further
        processing like quantization may be applied to the weights.

        Args:
            expert_load_view: A view of the expert load metrics tensor.
            logical_to_physical_map: Mapping from logical to physical experts.
            logical_replica_count: Count of replicas for each logical expert.

        """
        self.expert_weights = []
        for layer_idx, layer in enumerate(self.moe_layers):
            # Register the expert weights. EPLB only moves bytes, so 1-byte
            # dtypes NCCL lacks (e.g. E8M0, FP4x2) go as uint8 views.
            self.expert_weights.append(
                [
                    w.view(torch.uint8) if w.element_size() == 1 else w
                    for w in layer.get_expert_weights()
                ]
            )
            layer.set_eplb_state(
                moe_layer_idx=layer_idx,
                expert_load_view=expert_load_view,
                logical_to_physical_map=logical_to_physical_map,
                logical_replica_count=logical_replica_count,
            )

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None: ...


def get_mixture_of_experts_model(model: object) -> MixtureOfExperts | None:
    """Return the MixtureOfExperts contained within an arbitrary model.

    - If the model itself is a MixtureOfExperts, return the model directly.
    - If the model is a multi-modal model, and its `language_model` is a
      MixtureOfExperts, return the `language_model`.
    - If neither, return None.

    Args:
        model: Model being served.

    Returns:
        The MixtureOfExperts instance contained within the model, or None.

    """
    if is_mixture_of_experts(model):
        return model

    if isinstance(model, SupportsMultiModal):
        from .utils import StageMissingLayer

        try:
            mm_language_model = model.get_language_model()
            if not isinstance(mm_language_model, StageMissingLayer) and (
                is_mixture_of_experts(mm_language_model)
            ):
                return mm_language_model
        except NotImplementedError:
            logger.info_once("Cannot fetch language_model from MultiModal model")
            return None

    return None


def is_mixture_of_experts(model: object) -> TypeIs[MixtureOfExperts]:
    return (
        isinstance(model, MixtureOfExperts) and getattr(model, "num_moe_layers", 0) > 0
    )


@runtime_checkable
class HasNoOps(Protocol):
    has_noops: ClassVar[Literal[True]] = True


@overload
def has_noops(model: type[object]) -> TypeIs[type[HasNoOps]]: ...


@overload
def has_noops(model: object) -> TypeIs[HasNoOps]: ...


def has_noops(
    model: type[object] | object,
) -> TypeIs[type[HasNoOps]] | TypeIs[HasNoOps]:
    return getattr(model, "has_noops", False)


@runtime_checkable
class SupportsMambaPrefixCaching(Protocol):
    """The interface for attention-free Mamba models that support prefix
    caching. Hybrid models get the same methods from `IsHybrid`.
    """

    @classmethod
    def get_mamba_state_copy_func(cls) -> tuple["MambaStateCopyFunc", ...]:
        """Return copy functions for the model's Mamba states."""
        ...

    @classmethod
    def get_mamba_state_copy_funcs(
        cls,
        mamba_types: set["MambaAttentionBackendEnum"],
    ) -> "MambaStateCopyFuncsByType":
        """Map legacy copy functions to each requested Mamba backend."""
        copy_funcs = cls.get_mamba_state_copy_func()
        return {mamba_type: copy_funcs for mamba_type in mamba_types}


@runtime_checkable
class SupportsReplaySSM(Protocol):
    """The interface for models whose recurrent layers support ReplaySSM
    cached decode.

    This is currently experimental.
    """

    supports_replayssm: ClassVar[Literal[True]] = True


@overload
def supports_replayssm(model: type[object]) -> TypeIs[type[SupportsReplaySSM]]: ...


@overload
def supports_replayssm(model: object) -> TypeIs[SupportsReplaySSM]: ...


def supports_replayssm(
    model: type[object] | object,
) -> TypeIs[type[SupportsReplaySSM]] | TypeIs[SupportsReplaySSM]:
    return getattr(model, "supports_replayssm", False)


@runtime_checkable
class SupportsCrossEncoding(Protocol):
    """The interface required for all models that support cross encoding."""

    score_type: ClassVar["ScoreType"] = "cross-encoder"


@runtime_checkable
class SupportsLateInteraction(Protocol):
    """The interface required for all models that support late interaction.

    Late interaction models (like ColBERT) encode queries and documents
    separately into per-token embeddings, then compute similarity via
    MaxSim (max over document tokens, sum over query tokens).
    """

    score_type: ClassVar["ScoreType"] = "late-interaction"


class SupportsQuant:
    """The interface required for all models that support quantization."""

    hf_to_vllm_mapper: "WeightsMapper | None" = None
    packed_modules_mapping: dict[str, list[str]]
    quant_config: QuantizationConfig | None = None

    def __new__(cls, *args, **kwargs) -> Self:
        instance = super().__new__(cls)

        # find config passed in arguments and attach it to model for general use
        instance.quant_config = cls._find_quant_config(*args, **kwargs)

        cls._maybe_apply_model_mapping(instance)

        return instance

    @staticmethod
    def _find_quant_config(*args, **kwargs) -> QuantizationConfig | None:
        """Find quant config passed through model constructor args"""
        from vllm.config import VllmConfig  # avoid circular import

        args_values = list(args) + list(kwargs.values())
        for arg in args_values:
            if isinstance(arg, VllmConfig):
                return arg.quant_config

            if isinstance(arg, QuantizationConfig):
                return arg

        return None

    def _maybe_apply_model_mapping(self):
        """Apply model mappings to config for proper config-model matching"""
        if self.quant_config is None:
            return
        if (hf_to_vllm_mapper := self.hf_to_vllm_mapper) is not None:
            self.quant_config.apply_vllm_mapper(hf_to_vllm_mapper.get_rename_mapper())
        if packed_modules_mapping := getattr(self, "packed_modules_mapping", None):
            self.quant_config.packed_modules_mapping.update(packed_modules_mapping)


@runtime_checkable
class SupportsRealtime(Protocol):
    """The interface required for all models that support transcription."""

    supports_realtime: ClassVar[Literal[True]] = True

    realtime_max_tokens: ClassVar[int] = 1
    """Maximum tokens to generate per streaming audio segment.
    Override in subclasses based on the model's expected output length."""

    realtime_feeds_output_tokens: ClassVar[bool] = True
    """Whether the `/v1/realtime` route puts each output's token ids on the
    session's `input_stream`, for `buffer_realtime_audio` to read. A model
    that declares `persistent_state_stream_mode = "input_driven"` sets it
    false."""

    @classmethod
    def buffer_realtime_audio(
        cls,
        audio_stream: AsyncGenerator[np.ndarray, None],
        input_stream: asyncio.Queue[list[int]],
        model_config: "ModelConfig",
        language: str | None = None,
        request_prompt: str = "",
    ) -> AsyncGenerator["PromptType", None]:
        """Turn the session's audio stream into prompts for the engine.

        `language` and `request_prompt` are the `language` and `prompt` set in
        the realtime `session.update`.
        """
        ...


@overload
def supports_realtime(
    model: type[object],
) -> TypeIs[type[SupportsRealtime]]: ...


@overload
def supports_realtime(model: object) -> TypeIs[SupportsRealtime]: ...


def supports_realtime(
    model: type[object] | object,
) -> TypeIs[type[SupportsRealtime]] | TypeIs[SupportsRealtime]:
    return getattr(model, "supports_realtime", False)


@runtime_checkable
class SupportsTranscription(Protocol):
    """The interface required for all models that support transcription."""

    # Mapping from ISO639_1 language codes: language names
    supported_languages: ClassVar[Mapping[str, str]]

    supports_transcription: ClassVar[Literal[True]] = True

    supports_transcription_only: ClassVar[bool] = False
    """
    Transcription models can opt out of text generation by setting this to
    `True`.
    """
    supports_segment_timestamp: ClassVar[bool] = False
    """
    Enables the segment timestamp option for supported models by setting this to `True`.
    """

    supports_diarized_transcription: ClassVar[bool] = False
    """Enables the `diarized_json` response format for the model."""

    supports_explicit_language_detection: ClassVar[bool] = False
    """
    Transcription models that require an explicit language detection step
    (e.g. Whisper needs a separate forward pass to predict the language
    token) should set this to `True` and implement
    `get_language_detection_prompt` and
    `parse_language_detection_output` and
    `get_language_token_ids`.
    """

    supports_temperature_fallback: ClassVar[bool] = False
    """
    Enables the HF/OpenAI Whisper temperature fallback for greedy transcription:
    retry at increasing temperatures when the output looks degenerate (high
    gzip compression ratio or low average logprob).
    """

    no_space_languages: ClassVar[set[str]] = {"ja", "zh"}
    """
    Languages that don't need a space between words.
    For example, Japanese (ja) and Chinese (zh) don't need a space between words.
    """

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # language codes in supported_languages
        # that don't exist in the full language map
        invalid = set(cls.supported_languages) - set(LANGUAGES.keys())
        if invalid:
            raise ValueError(
                f"{cls.__name__}.supported_languages contains invalid "
                f"language codes: {sorted(invalid)}\n. "
                f"Valid choices are: {sorted(LANGUAGES.keys())}"
            )

    @classmethod
    def get_generation_prompt(
        cls,
        stt_params: "SpeechToTextParams",
    ) -> "PromptType":
        """Get the prompt for the ASR model.
        The model has control over the construction, as long as it
        returns a valid PromptType."""
        ...

    @classmethod
    def get_other_languages(cls) -> Mapping[str, str]:
        # other possible language codes from the whisper map
        return {k: v for k, v in LANGUAGES.items() if k not in cls.supported_languages}

    @classmethod
    def validate_language(cls, language: str | None) -> str | None:
        """Ensure the language specified in the transcription request
        is a valid ISO 639-1 language code. If the request language is
        valid, but not natively supported by the model, trigger a
        warning (but not an exception).
        """
        if language is None or language in cls.supported_languages:
            return language
        elif language in cls.get_other_languages():
            logger.warning(
                "Language %r is not natively supported by %s; "
                "results may be less accurate. Supported languages: %r",
                language,
                cls.__name__,
                list(cls.supported_languages.keys()),
            )
            return language
        else:
            raise ValueError(
                f"Unsupported language: {language!r}.  Must be one of "
                f"{list(cls.supported_languages.keys())}."
            )

    @classmethod
    def validate_transcript_mode(
        cls, transcript_mode: str | None, model_config: "ModelConfig"
    ) -> str | None:
        """Validate the transcript style of a transcription request (e.g.
        `"verbatim"` keeps fillers and repetitions, `"clean"` removes them)
        and return the mode to use, filling in the model's default when the
        request leaves it out. Models that support modes override this; the
        others reject an explicit mode.
        """
        if transcript_mode is not None:
            raise ValueError(
                f"{cls.__name__} does not support transcript_mode "
                f"(got {transcript_mode!r})."
            )
        return None

    @classmethod
    def get_speech_to_text_config(
        cls, model_config: "ModelConfig", task_type: Literal["transcribe", "translate"]
    ) -> "SpeechToTextConfig":
        """Get the speech to text config for the ASR model."""
        ...

    @classmethod
    def get_num_audio_tokens(
        cls,
        audio_duration_s: float,
        stt_config: "SpeechToTextConfig",
        model_config: "ModelConfig",
    ) -> int | None:
        """Map from audio duration to number of audio tokens produced by the ASR
        model, without running a forward pass.
        This is used for estimating the amount of processing for this audio.
        """
        return None

    @classmethod
    def post_process_output(cls, text: str, model_config: "ModelConfig") -> str:
        """Post-process the raw model output text.

        Some ASR models output structured formats (e.g., language tags,
        special tokens) that need to be stripped before returning to the user.

        Args:
            text: Raw decoded text from the model.
            model_config: The config of the model.

        Returns:
            Cleaned transcription text.

        """
        return text

    @classmethod
    def parse_diarized_transcript(
        cls, text: str, model_config: "ModelConfig"
    ) -> list[DiarizedTranscriptionSegment]:
        """Parse the model-specific diarized transcript format.

        Receives the raw decoded output of one audio chunk, without
        `post_process_output` applied, and returns timestamps relative to that
        chunk. Only models that set `supports_diarized_transcription` must
        override this method.
        """
        raise NotImplementedError

    @classmethod
    def get_streaming_diarized_parser_cls(
        cls,
    ) -> type[StreamingDiarizedTranscriptParser]:
        """Return a stateful parser class for streamed `diarized_json` output.

        The default sends all segments once the output is complete. Models
        whose output marks where each segment ends can return a parser that
        sends each segment as soon as it is final.
        """
        return StreamingDiarizedTranscriptParser

    @classmethod
    def get_streaming_post_processor_cls(
        cls,
    ) -> type[StreamingTranscriptionPostProcessor]:
        """Return a stateful post-processor class for streaming output deltas.

        Each instance receives the next decoded text delta and whether the
        request output is final. It returns the cleaned delta that should be
        sent to the client.
        """
        return StreamingTranscriptionPostProcessor

    @classmethod
    def get_language_detection_prompt(
        cls,
        audio: np.ndarray,
        stt_config: "SpeechToTextConfig",
    ) -> "PromptType":
        """Return a prompt that triggers language detection.

        Only needs to be implemented when
        `supports_explicit_language_detection` is `True`.
        """
        raise NotImplementedError

    @classmethod
    def parse_language_detection_output(
        cls,
        token_ids: list[int],
        tokenizer: "TokenizerLike",
    ) -> str:
        """Parse the detected language from model output token IDs.

        Only needs to be implemented when
        `supports_explicit_language_detection` is `True`.
        """
        raise NotImplementedError

    @classmethod
    def get_language_token_ids(
        cls,
        tokenizer: "TokenizerLike",
    ) -> list[int] | None:
        """Return token IDs that represent valid language tokens.

        Used to constrain language detection to only produce valid language tokens.

        Only needs to be implemented when
        `supports_explicit_language_detection` is `True`.
        """
        raise NotImplementedError


@overload
def supports_transcription(
    model: type[object],
) -> TypeIs[type[SupportsTranscription]]: ...


@overload
def supports_transcription(model: object) -> TypeIs[SupportsTranscription]: ...


def supports_transcription(
    model: type[object] | object,
) -> TypeIs[type[SupportsTranscription]] | TypeIs[SupportsTranscription]:
    return getattr(model, "supports_transcription", False)


@runtime_checkable
class SpeculativeDraftModel(Protocol):  # unref: ignore[unused-class]
    """The interface of a speculative decoding draft model which declares the
    speculator it's for. This is read through the model registry, so that it's
    available without importing the model.
    """

    speculator_config_class: ClassVar[type["SpeculatorConfig"]]
    """The config class of the speculator that this is a draft model of.
    Unless a speculative method is configured that the checkpoint can't
    override, a draft checkpoint with this model's architecture uses this
    speculator."""


@runtime_checkable
class SupportsEagleBase(Protocol):
    """Base interface for models that support EAGLE-based speculative decoding."""

    has_own_lm_head: bool = False
    """
    A flag that indicates this model has trained its own lm_head.
    """

    has_own_embed_tokens: bool = False
    """
    A flag that indicates this model has trained its own input embeddings.
    """


@overload
def supports_any_eagle(model: type[object]) -> TypeIs[type[SupportsEagleBase]]: ...


@overload
def supports_any_eagle(model: object) -> TypeIs[SupportsEagleBase]: ...


def supports_any_eagle(
    model: type[object] | object,
) -> TypeIs[type[SupportsEagleBase]] | TypeIs[SupportsEagleBase]:
    """Check if model supports any EAGLE variant (1, 2, or 3)."""
    return supports_eagle(model) or supports_eagle3(model)


class LocalArgmaxMixin:
    """Mixin for draft model heads in speculative decoding.

    Provides a D2T-aware `get_top_tokens` that preserves the
    local-argmax communication reduction even when the draft vocabulary
    is smaller than the target vocabulary.

    When `draft_id_to_target_id` is present (shape `(draft_vocab_size,)`,
    containing per-token offset to target vocab id), the draft argmax index
    `k` is mapped to the target vocab id via::

        target_id = k + draft_id_to_target_id[k]

    This is mathematically equivalent to computing the full-vocab scatter
    logits and taking the global argmax, but requires only
    O(batch * 2 * tp_size) communication instead of O(batch * vocab_size).

    Requires the subclass to expose:
        `self.logits_processor`: LogitsProcessor
        `self.lm_head`: ParallelLMHead
        `self.draft_id_to_target_id` (optional): nn.Parameter
    """

    logits_processor: "LogitsProcessor"
    lm_head: "ParallelLMHead"

    def get_top_tokens(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Vocab-parallel argmax with optional D2T remapping."""
        top = self.logits_processor.get_top_tokens(
            self.lm_head,
            hidden_states,
        )
        d2t = getattr(self, "draft_id_to_target_id", None)
        if d2t is not None:
            top = top + d2t[top]
        return top


class EagleModelMixin:
    start_layer: int
    end_layer: int
    aux_hidden_state_layers: tuple[int, ...] = ()
    # Dtype of the aux hidden-state taps; None means the model dtype.
    aux_hidden_state_dtype: ClassVar[torch.dtype | None] = None
    supports_aux_hidden_states_over_pp: ClassVar[bool] = False
    AUX_HIDDEN_STATE_KEY: ClassVar[str] = "aux_hidden_states_"
    _aux_slot_base_cached: int = 0
    # The previous PP stage takes the aux hidden state at its last layer,
    # which is this stage's start_layer.
    _aux_first_local_layer: int = 0

    def _set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        self.aux_hidden_state_layers = tuple(sorted(set(layers)))
        self._aux_slot_base_cached = 0
        self._aux_first_local_layer = 0
        self._cache_aux_pp_layout()

    def _cache_aux_pp_layout(self) -> None:
        from vllm.distributed.parallel_state import (
            get_pp_group,
            model_parallel_is_initialized,
        )

        if not model_parallel_is_initialized():
            return
        pp = get_pp_group()
        if pp.world_size < 2 or pp.is_first_rank:
            return
        self._aux_slot_base_cached = bisect_right(
            self.aux_hidden_state_layers, self.start_layer
        )
        self._aux_first_local_layer = self.start_layer + 1

    def _maybe_add_hidden_state(
        self,
        aux_hidden_states: list[torch.Tensor],
        layer_idx: int,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> list[torch.Tensor]:
        if (
            layer_idx >= self._aux_first_local_layer
            and layer_idx in self.aux_hidden_state_layers
        ):
            if residual is None:
                # The first layer updates its residual (the embeddings) in place
                value = hidden_states.clone()
            else:
                value = hidden_states + residual
            aux_hidden_states.append(value)
        return aux_hidden_states

    def pack_local_aux_hidden_states(
        self, aux_hidden_states: list[torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        if not aux_hidden_states:
            return {}
        base = self._aux_slot_base_cached
        return {
            f"{self.AUX_HIDDEN_STATE_KEY}{base + i}": t
            for i, t in enumerate(aux_hidden_states)
        }

    def aux_hidden_state_slot_keys(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """`IntermediateTensors` keys of the aux hidden states this PP stage
        receives from earlier stages, and of those it takes and sends on (none
        on the last stage).

        The forward returns only the aux hidden states this stage takes; the
        runner adds the received ones once, on the last stage.
        """
        from vllm.distributed.parallel_state import get_pp_group

        pp = get_pp_group()
        if pp.world_size < 2:
            return (), ()
        base = self._aux_slot_base_cached
        end = (
            base
            if pp.is_last_rank
            else bisect_right(self.aux_hidden_state_layers, self.end_layer)
        )
        key = self.AUX_HIDDEN_STATE_KEY
        return (
            tuple(f"{key}{i}" for i in range(base)),
            tuple(f"{key}{i}" for i in range(base, end)),
        )

    def collect_remote_aux_hidden_states(
        self, intermediate_tensors: "IntermediateTensors | None"
    ) -> list[torch.Tensor]:
        """Deprecated, kept for out-of-tree models: returns []. The model runner
        now adds the earlier PP stages' aux hidden states on the last stage."""
        return []


def _get_decoder_holder(model: object) -> object:
    parent_ref = model
    if hasattr(model, "get_language_model"):
        parent_ref = model.get_language_model()
    elif hasattr(model, "language_model"):
        parent_ref = model.language_model
    # The Transformers modeling backend's `.model` is the HF model, not the decoder
    if isinstance(parent_ref, EagleModelMixin):
        return parent_ref
    # A multimodal model that builds its decoder inside `_mark_language_model`
    # has get_language_model() return the decoder itself, with no `.model`.
    return getattr(parent_ref, "model", parent_ref)


def get_eagle_decoder(model: object) -> EagleModelMixin | None:
    """The decoder of `model` that takes the aux hidden states, if any."""
    holder = _get_decoder_holder(model)
    return holder if isinstance(holder, EagleModelMixin) else None


@runtime_checkable
class SupportsEagle(SupportsEagleBase, Protocol):
    """The interface required for models that support
    EAGLE-1 and EAGLE-2 speculative decoding."""

    supports_eagle: ClassVar[Literal[True]] = True
    """
    A flag that indicates this model supports EAGLE-1 and EAGLE-2 
    speculative decoding.

    Note:
        There is no need to redefine this flag if this class is in the
        MRO of your model class.
    """


@overload
def supports_eagle(model: type[object]) -> TypeIs[type[SupportsEagle]]: ...


@overload
def supports_eagle(model: object) -> TypeIs[SupportsEagle]: ...


def supports_eagle(
    model: type[object] | object,
) -> TypeIs[type[SupportsEagle]] | TypeIs[SupportsEagle]:
    return isinstance(model, SupportsEagle)


@runtime_checkable
class SupportsEagle3(SupportsEagleBase, Protocol):
    """The interface required for models that support
    EAGLE-3 speculative decoding."""

    supports_eagle3: ClassVar[Literal[True]] = True
    """
    A flag that indicates this model supports EAGLE-3 
    speculative decoding.

    Note:
        There is no need to redefine this flag if this class is in the
        MRO of your model class.
    """

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        """Set which layers should output auxiliary hidden states for EAGLE-3.

        Args:
            layers: Tuple of layer indices that should output auxiliary
                hidden states.

        """
        holder = get_eagle_decoder(self)
        assert holder is not None, (
            "Model instance must inherit from EagleModelMixin to set auxiliary layers"
        )
        holder._set_aux_hidden_state_layers(layers)

    def get_eagle3_default_aux_hidden_state_layers(self) -> tuple[int, ...]:
        """Get the default layer indices that should output auxiliary hidden states
        for EAGLE-3 for this model. Models can override this method to provide
        different default layers based on their architecture, but it is encouraged
        to instead include the layer specification in the model's config if possible.

        Returns:
            Tuple of layer indices for auxiliary hidden state outputs.

        """
        holder = _get_decoder_holder(self)
        assert hasattr(holder, "layers"), (
            "Model instance must have 'layers' attribute to get number of layers"
        )
        num_layers = len(holder.layers)
        return (2, num_layers // 2, num_layers - 3)


@overload
def supports_eagle3(model: type[object]) -> TypeIs[type[SupportsEagle3]]: ...


@overload
def supports_eagle3(model: object) -> TypeIs[SupportsEagle3]: ...


def supports_eagle3(
    model: type[object] | object,
) -> TypeIs[type[SupportsEagle3]] | TypeIs[SupportsEagle3]:
    return isinstance(model, SupportsEagle3)


@runtime_checkable
class SupportsMRoPE(Protocol):
    """The interface required for all models that support M-RoPE."""

    supports_mrope: ClassVar[Literal[True]] = True
    """
    A flag that indicates this model supports M-RoPE.

    Note:
        There is no need to redefine this flag if this class is in the
        MRO of your model class.
    """

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list["MultiModalFeatureSpec"],
    ) -> tuple[torch.Tensor, int]:
        """Get M-RoPE input positions and delta value for this specific model.

        This method should be implemented by each model that supports M-RoPE
        to provide model-specific logic for computing input positions.

        Args:
            input_tokens: List of input token IDs
            mm_features: Information about each multi-modal data item

        Returns:
            llm_positions: Tensor of shape `[num_dims, num_tokens]`, one row
                per M-RoPE position channel (e.g. T/H/W).
            mrope_position_delta: Delta for position calculations.

        """
        ...


@overload
def supports_mrope(model: type[object]) -> TypeIs[type[SupportsMRoPE]]: ...


@overload
def supports_mrope(model: object) -> TypeIs[SupportsMRoPE]: ...


def supports_mrope(
    model: type[object] | object,
) -> TypeIs[type[SupportsMRoPE]] | TypeIs[SupportsMRoPE]:
    return isinstance(model, SupportsMRoPE)


@runtime_checkable
class SupportsEncoderCudaGraph(Protocol):
    """Interface for models whose vision encoder supports CUDA graph
    capture/replay.

    Models implement these methods to provide the
    `EncoderCudaGraphManager` with all model-specific logic
    (input handling, metadata computation, forward pass) without the
    manager needing to know model internals.
    """

    supports_encoder_cudagraph: ClassVar[Literal[True]] = True

    def get_encoder_cudagraph_config(self) -> "EncoderCudaGraphConfig": ...

    def get_input_modality(
        self,
        mm_kwargs: dict[str, Any],
    ) -> str:
        """Return the modality of the inputs (default: image-only)."""
        return "image"

    def get_max_frames_per_video(
        self,
    ) -> int:
        """Return model-specific max frames per video."""
        ...

    def get_encoder_cudagraph_budget_range(
        self,
        vllm_config: "VllmConfig",
    ) -> tuple[int, int]:
        """Return (min_token_budget, max_token_budget) for auto-inference.

        - min_token_budget: estimated smallest possible encoder input
          (e.g. 64 for a 224x224 image)
        - max_token_budget: estimated largest budget worth capturing
          (e.g. max_num_batched_tokens)

        Used when `encoder_cudagraph_token_budgets` and/or
        `encoder_cudagraph_max_vision_items_per_batch` are not explicitly
        specified by the user.
        """
        # Min: about one small image (224x224, patch_size=14, 2x2 merge ->
        # 64 tokens).
        return (
            64,
            min(
                vllm_config.scheduler_config.max_num_batched_tokens,
                vllm_config.model_config.max_model_len,
            ),
        )

    def get_encoder_cudagraph_item_specs(
        self,
        mm_kwargs: dict[str, Any],
    ) -> list["EncoderItemSpec"]:
        """Return specs describing each item in the batch.

        Replaces the former separate methods for num_items,
        per_item_output_tokens, and per_item_input_sizes.
        The manager derives all three from this single return value.
        """
        ...

    def select_encoder_cudagraph_items(
        self,
        mm_kwargs: dict[str, Any],
        indices: list[int],
    ) -> dict[str, Any]:
        """Select a subset of items and return mm_kwargs for the sub-batch.

        Called by the manager during greedy packing and DP sharding to
        extract inputs for a specific set of items (e.g. images at
        indices [0, 3, 5]).  The implementation is model-specific
        because input formats differ:

        - Qwen-family: slice concatenated pixel_values by cumulative
          patch offsets, subset grid_thw by indices.
        - Batched models (CLIP): index pixel_values along dim 0.

        Models that configure `EncoderCudaGraphConfig.capture_axes` must
        additionally store the resolved per-axis keys (one key per axis, in
        order) under `ENCODER_CUDAGRAPH_AXIS_KEYS_KWARG` in the returned
        dict; the manager pops it before the kwargs are used elsewhere.
        """
        ...

    def postprocess_encoder_output(
        self,
        outputs: dict[str, torch.Tensor],
        indices: list[int],
        per_item_out_tokens: list[int],
        dest: dict[int, torch.Tensor] | list[torch.Tensor | None],
        clone: bool = False,
        batch_mm_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Post-process encoder output, directly call scatter_output_slices by default.

        By default, delegates directly to scatter_output_slices.
        Override this for models that require additional processing on the raw
        encoder output prior to scattering, e.g. Step3-VL, which merges features
        according to dynamic patch counts before scattering.

        With `clone=True`, the tensors written to `dest` must not alias
        `outputs`: they are graph output buffers, shared across the token
        budgets of a path, that the next replay overwrites.
        """
        from vllm.model_executor.models.utils import scatter_output_slices

        scatter_output_slices(
            outputs["default"], indices, per_item_out_tokens, dest, clone
        )

    def prepare_encoder_cudagraph_capture_inputs(
        self,
        token_budget: int,
        max_batch_size: int,
        max_frames_per_batch: int,
        device: torch.device,
        dtype: torch.dtype,
        path: str = "default",
        axis_keys: tuple[Hashable, ...] | None = None,
    ) -> "EncoderCudaGraphCaptureInputs":
        """Create dummy inputs and buffers for CUDA graph capture.

        Args:
            token_budget: Token budget the capture is sized for.
            max_batch_size: Maximum number of items in a captured batch.
            max_frames_per_batch: Maximum number of frames in a captured batch.
            device: Device the dummy inputs and buffers are created on.
            dtype: Dtype of the dummy inputs and buffers.
            path: Configured encoder path.
            axis_keys: The resolved capture-axis keys (one per axis of
                `EncoderCudaGraphConfig.capture_axes`) this capture is for.
                None or empty when no capture axes are configured; models
                without capture axes ignore it.

        """
        ...

    def prepare_encoder_cudagraph_replay_buffers(
        self,
        mm_kwargs: dict[str, Any],
        max_batch_size: int,
        max_frames_per_batch: int,
        path: str = "default",
    ) -> "EncoderCudaGraphReplayBuffers":
        """Compute buffer values from actual batch inputs for replay.

        Must provide every capture buffer that smaller budgets share as a prefix
        view: other budgets' captures overwrite its capture-time contents, so
        the manager raises if replay omits it.
        """
        ...

    def encoder_cudagraph_forward(
        self,
        values: dict[str, torch.Tensor],
        path: str = "default",
    ) -> torch.Tensor:
        """Run the encoder forward pass with precomputed buffers.

        Used during both CUDA graph capture and replay.
        """
        ...

    def encoder_eager_forward(
        self,
        mm_kwargs: dict[str, Any],
        path: str = "default",
    ) -> torch.Tensor:
        """Run the encoder forward pass without precomputed buffers.

        Used as eager fallback when inputs exceed all budgets.
        """
        ...


@overload
def supports_encoder_cudagraph(
    model: type[object],
) -> TypeIs[type[SupportsEncoderCudaGraph]]: ...


@overload
def supports_encoder_cudagraph(
    model: object,
) -> TypeIs[SupportsEncoderCudaGraph]: ...


def supports_encoder_cudagraph(
    model: type[object] | object,
) -> TypeIs[type[SupportsEncoderCudaGraph]] | TypeIs[SupportsEncoderCudaGraph]:
    return isinstance(model, SupportsEncoderCudaGraph)
