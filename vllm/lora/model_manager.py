# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from collections.abc import Callable, Mapping, Sequence
from typing import TypeVar

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.config.lora import LoRAConfig
from vllm.logger import init_logger
from vllm.lora.layers import (
    BaseClassificationHeadWithLoRA,
    BaseLayerWithLoRA,
    ClassificationHeadWithLoRA,
    FusedMoE3DWithLoRA,
    FusedMoEWithLoRA,
    LoRAMapping,
    LoRAMappingType,
    TokenClassificationHeadWithLoRA,
)
from vllm.lora.lora_model import LoRAModel, MoEEPLoadSpec
from vllm.lora.lora_weights import (
    LoRAFullModuleWeights,
    LoRALayerWeights,
    PackedLoRALayerWeights,
)
from vllm.lora.punica_wrapper import PunicaWrapperBase, get_punica_wrapper
from vllm.lora.slot_copy import (
    _describe_tensor,
    _TensorMetadata,
    copy_lora_slot_weights,
)
from vllm.lora.utils import (
    from_layer,
    from_layer_classification,
    from_layer_logits_processor,
    get_supported_lora_modules,
    is_in_target_modules,
    is_moe_model,
    is_supported_lora_module,
    process_packed_modules_mapping,
    replace_submodule,
)
from vllm.model_executor.layers.fused_moe import MoERunner
from vllm.model_executor.layers.pooler.tokwise import TokenPooler
from vllm.model_executor.models import (
    SupportsLoRA,
    is_pooling_model,
    supports_multimodal,
)
from vllm.model_executor.models.module_mapping import MultiModelKeys
from vllm.model_executor.models.utils import PPMissingLayer
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.encoder_budget import MultiModalBudget
from vllm.utils.cache import LRUCache
from vllm.utils.torch_utils import PIN_MEMORY

logger = init_logger(__name__)

T = TypeVar("T")
DEFAULT_LANGUAGE_WRAPPER_KEY = "language_model"


def _as_slices(
    weights: torch.Tensor | Sequence[torch.Tensor | None] | None,
    count: int = 1,
) -> tuple[torch.Tensor | None, ...]:
    """One entry per physical factor; None leaves every slice unchanged."""
    if weights is None:
        return (None,) * count
    return (weights,) if isinstance(weights, torch.Tensor) else tuple(weights)


LoRAWeightMapping = Mapping[
    str,
    tuple[
        torch.Tensor | Sequence[torch.Tensor | None] | None,
        torch.Tensor | Sequence[torch.Tensor | None] | None,
    ],
]


class SupportsLoRAModel(nn.Module, SupportsLoRA): ...


class AdapterLRUCache(LRUCache[int, T]):
    def __init__(self, capacity: int, deactivate_fn: Callable[[int], object]):
        super().__init__(capacity)
        self.deactivate_fn = deactivate_fn

    def _on_remove(self, key: int, value: T | None):
        logger.debug("Removing adapter int id: %d", key)
        self.deactivate_fn(key)
        return super()._on_remove(key, value)


class LoRAModelManager:
    """A manager that manages multiple LoRA-fine-tuned models."""

    def __init__(
        self,
        model: SupportsLoRAModel,
        max_num_seqs: int,
        max_num_batched_tokens: int,
        vocab_size: int,
        lora_config: LoRAConfig,
        device: torch.device,
        vllm_config: VllmConfig,
    ):
        """Create a LoRAModelManager and adapter for a given model.

        Args:
            model: the model to be adapted.
            max_num_seqs: the maximum number of sequences model can run in a
                single batch.
            max_num_batched_tokens: the maximum number of tokens model can run
                in a single batch.
            vocab_size: the vocab size of the model.
            lora_config: the LoRA configuration.
            device: the device the LoRA tensors are placed on.
            vllm_config: the vLLM config for this engine.

        """
        self.model: SupportsLoRAModel = model
        self.supported_lora_modules = get_supported_lora_modules(self.model)
        assert self.supported_lora_modules, (
            f"No supported LoRA modules found in {self.model.__class__.__name__}."
        )

        self.adapter_type = "LoRA"
        self.lora_config = lora_config
        self.device = device
        self.max_num_seqs = max_num_seqs
        assert self.capacity >= self.lora_slots
        self._registered_adapters: AdapterLRUCache[LoRAModel] = AdapterLRUCache(
            self.capacity, self.deactivate_adapter
        )
        self._active_adapters: AdapterLRUCache[None] = AdapterLRUCache(
            self.lora_slots, self._deactivate_adapter
        )
        self.max_num_batched_tokens = math.ceil(max_num_batched_tokens / 8) * 8
        self.lora_index_to_id: list[int | None] = [None] * self.lora_slots
        self._slot_update_targets: dict[
            int,
            dict[
                str,
                tuple[
                    tuple[_TensorMetadata | None, ...],
                    tuple[_TensorMetadata | None, ...],
                ],
            ],
        ] = {}
        self.vocab_size = vocab_size

        self.is_pooling_model = is_pooling_model(self.model)
        self._pooling_task = (
            vllm_config.model_config.get_pooling_task(
                tuple(self.model.pooler.get_supported_tasks())
            )
            if self.is_pooling_model
            else None
        )
        self.packed_modules: dict[str, list[str]] = {}
        self.modules: dict[str, BaseLayerWithLoRA] = {}
        self._last_mapping: LoRAMapping | None = None
        self._last_slot_layout: tuple[int | None, ...] | None = None
        is_moe = is_moe_model(self.model)
        self._is_moe = is_moe

        self.supported_modules_to_save = (
            {"score", "classifier"}
            if self._pooling_task in {"classify", "token_classify"}
            else set()
        )

        # Mixed-format and shared-outer adapters both use FusedMoEWithLoRA.
        # FusedMoE3DWithLoRA only implements the fused gate/up PEFT pair.
        self._enable_mixed_moe_lora_format = (
            is_moe and lora_config.enable_mixed_moe_lora_format
        )
        self._enable_moe_shared_loras = is_moe and lora_config.enable_moe_shared_loras
        self._is_3d_moe_model = (
            self._is_moe
            and self.model.is_3d_moe_weight
            and not self._enable_mixed_moe_lora_format
            and not self._enable_moe_shared_loras
        )
        self.packed_modules_mapping = process_packed_modules_mapping(
            self.model,
            force_2d_moe=self._enable_mixed_moe_lora_format,
            enable_moe_shared_loras=self._enable_moe_shared_loras,
        )
        self._is_non_gated_moe = is_moe and self.model.is_non_gated_moe
        self._use_ep = bool(
            vllm_config and vllm_config.parallel_config.enable_expert_parallel
        )
        self._init_punica_wrapper(max_num_batched_tokens, vllm_config)
        self._create_lora_modules()

        self._classification_head: tuple[str, BaseClassificationHeadWithLoRA] | None = (
            None
        )
        if self.is_pooling_model:
            classification_heads = [
                (module_name, module)
                for module_name, module in self.modules.items()
                if isinstance(module, BaseClassificationHeadWithLoRA)
            ]
            if classification_heads:
                assert len(classification_heads) == 1, (
                    "Expected 1 classification head, but found "
                    f"{len(classification_heads)}."
                )
                self._classification_head = classification_heads[0]
                _, classification_head = self._classification_head
                if isinstance(classification_head, TokenClassificationHeadWithLoRA):
                    self.model.pooler.pooling.output_sizes_fn = (
                        classification_head.get_output_num_labels
                    )

        self.moe_ep_load_spec: MoEEPLoadSpec | None = self._build_moe_ep_load_spec()

        self.model.lora_manager = self

    def _init_punica_wrapper(
        self, max_num_batched_tokens: int, vllm_config: VllmConfig
    ) -> None:
        # Used to indicate whether the model is a multimodal model
        self.supports_mm: bool = (
            supports_multimodal(self.model)
            # In case the model only supports LoRA for
            # text modules (e.g. ChatGLM)
            and hasattr(self.model, "get_mm_mapping")
        )
        self.punica_wrapper_mapping: dict[str, PunicaWrapperBase] = {}
        if self.supports_mm:
            self._maybe_init_mm(vllm_config, max_num_batched_tokens)
        else:
            llm_punica_wrapper = get_punica_wrapper(
                max_num_batched_tokens,
                max_batches=self.max_num_seqs,
                device=self.device,
                lora_config=self.lora_config,
            )

            self.punica_wrapper_mapping[DEFAULT_LANGUAGE_WRAPPER_KEY] = (
                llm_punica_wrapper
            )

    def _maybe_init_mm(
        self,
        vllm_config: VllmConfig,
        max_num_batched_tokens: int,
    ) -> None:
        mm_registry = MULTIMODAL_REGISTRY

        self.supports_tower_connector_lora = False
        self.mm_mapping: MultiModelKeys = self.model.get_mm_mapping()

        # Only one language model can be included in the model.
        assert len(self.mm_mapping.language_model) == 1

        # Language model punica wrapper
        llm_punica_wrapper = get_punica_wrapper(
            max_num_batched_tokens,
            max_batches=self.max_num_seqs,
            device=self.device,
            lora_config=self.lora_config,
        )

        lm_prefix = self.mm_mapping.language_model[0]
        self.punica_wrapper_mapping[lm_prefix] = llm_punica_wrapper

        # First, determine if the model supports tower connector LoRA.
        self.supports_tower_connector_lora = (
            self.supports_mm and self.model.supports_tower_connector_lora
        )

        # Then, handle the case where the feature is disabled in the config.
        if not self.lora_config.enable_tower_connector_lora:
            if self.supports_tower_connector_lora:
                logger.info(
                    "%s supports adding LoRA to the tower modules. If needed, "
                    "please set `enable_tower_connector_lora=True`.",
                    self.model.__class__.__name__,
                )
            self.supports_tower_connector_lora = False
            return

        # After this point, the feature is enabled in the config.
        # Now check if it's supported by the model.
        if not self.supports_tower_connector_lora:
            # Enabled but not supported: log warning and return.
            logger.warning(
                "LoRA with tower connector is enabled, but the model %s "
                "does not support it. This will be ignored.",
                self.model.__class__.__name__,
            )
            return

        # Check if initialize the language model only.
        if (
            vllm_config.model_config.multimodal_config
            and vllm_config.model_config.multimodal_config.language_model_only
        ):
            logger.warning(
                "Disabling `enable_tower_connector_lora` because the multimodal "
                "model is configured to initialize the language model only."
            )
            self.supports_tower_connector_lora = False
            return

        logger.warning(
            "LoRA for the tower and connector of multimodal models is "
            "experimental and may contain bugs. Please report any related issues on "
            "GitHub if you encounter them."
        )

        mm_budget = MultiModalBudget(vllm_config, mm_registry)
        limit_per_prompt = max(mm_budget.mm_max_items_per_prompt.values())
        max_lora_tokens = mm_budget.get_encoder_budget()
        lora_token_counts_by_modality = [
            self.model.get_mm_lora_token_counts(
                modality=modality,
                mm_kwargs=None,
                num_mm_embeds=max_lora_tokens,
            )
            for modality in mm_budget.mm_max_toks_per_item
        ]
        num_encoder_tokens = max(
            tower_tokens for tower_tokens, _ in lora_token_counts_by_modality
        )

        # Tower wrappers
        tower_punica_wrapper = get_punica_wrapper(
            num_encoder_tokens,
            max_batches=self.max_num_seqs * limit_per_prompt,
            device=self.device,
            lora_config=self.lora_config,
        )
        for prefix in self.mm_mapping.tower_model:
            self.punica_wrapper_mapping[prefix] = tower_punica_wrapper

        # Use wrapper for connector if present.
        if self.mm_mapping.connector:
            connector_tokens = max(
                (
                    connector_tokens
                    for _, connector_tokens in lora_token_counts_by_modality
                    if connector_tokens is not None
                ),
                default=None,
            )
            if connector_tokens is not None:
                connector_punica_wrapper = get_punica_wrapper(
                    connector_tokens,
                    max_batches=self.max_num_seqs * limit_per_prompt,
                    device=self.device,
                    lora_config=self.lora_config,
                )
                for prefix in self.mm_mapping.connector:
                    self.punica_wrapper_mapping[prefix] = connector_punica_wrapper
            else:
                logger.warning_once(
                    "Connector LoRA support disabled: get_mm_lora_token_counts() "
                    "returned no connector token counts, which are required to "
                    "determine the connector's token budget for LoRA operations."
                )

    def __len__(self) -> int:
        return len(self._registered_adapters)

    @property
    def capacity(self) -> int:
        assert self.lora_config.max_cpu_loras is not None
        return self.lora_config.max_cpu_loras

    @property
    def lora_slots(self) -> int:
        return self.lora_config.max_loras

    @property
    def adapter_slots(self) -> int:
        return self.lora_slots

    def activate_adapter(
        self,
        lora_id: int,
    ) -> bool:
        """Move LoRA into a GPU buffer to be used in the forward pass."""
        if lora_id in self._active_adapters:
            return False
        first_free_slot = next(
            (
                (i, lora_id)
                for i, lora_id in enumerate(self.lora_index_to_id)
                if lora_id is None
            ),
            None,
        )
        if first_free_slot is None:
            raise ValueError("No free lora slots")
        index, _ = first_free_slot
        lora_model = self._registered_adapters[lora_id]
        logger.debug(
            "Activating LoRA. int id: %d, slot index: %d", lora_model.id, index
        )
        num_lora_weights_applied = 0
        for module_name, module in self.modules.items():
            if isinstance(module, BaseClassificationHeadWithLoRA):
                full_module = self._get_module_to_save_weights(lora_model, module_name)
                if full_module is None:
                    module.reset_module_to_save(index)
                else:
                    module.set_module_to_save(
                        index, full_module.weight, full_module.bias
                    )

            module_lora = self._get_lora_layer_weights(lora_model, module_name)
            if not module_lora:
                module.reset_lora(index)
                logger.debug(
                    "No LoRA weights found for module %s, skipping.", module_name
                )
                continue

            module.set_lora(
                index,
                module_lora.lora_a,
                module_lora.lora_b,
            )
            num_lora_weights_applied += 1
            logger.debug("Successfully loaded LoRA weights for module %s.", module_name)
        if num_lora_weights_applied == 0:
            logger.debug_once(
                "No LoRA weights were applied for adapter %s on this worker. "
                "Requests may use the base model; check --lora-target-modules. "
                "This may be expected with pipeline or expert parallelism.",
                lora_model.id,
            )
        self._active_adapters[lora_id] = None
        self.lora_index_to_id[index] = lora_model.id
        return True

    def _deactivate_adapter(self, lora_id: int):
        self._slot_update_targets.pop(lora_id, None)
        try:
            index = self.lora_index_to_id.index(lora_id)
            self.lora_index_to_id[index] = None
        except ValueError:
            pass

    def _get_adapter_slot(self, adapter_id: int) -> int | None:
        try:
            return self.lora_index_to_id.index(adapter_id)
        except ValueError:
            return None

    def _adapter_update_targets(
        self, module: BaseLayerWithLoRA, index: int, cached: LoRALayerWeights
    ) -> tuple[tuple[_TensorMetadata | None, ...], tuple[_TensorMetadata | None, ...]]:
        """Locate loaded factor regions, using metadata without copying tensors."""
        views = module._slot_weights(index)
        max_rank = (
            module.w2_lora_a_stacked[0].shape[-2]
            if isinstance(module, FusedMoEWithLoRA)
            else self.lora_config.max_lora_rank
        )
        old_a, old_b = _as_slices(cached.lora_a), _as_slices(cached.lora_b)
        if (
            len(old_a) != len(views[0])
            and isinstance(cached.lora_a, list)
            and hasattr(module, "expand_packed_lora")
        ):
            old_a, old_b = module.expand_packed_lora(list(old_a), list(old_b))
        targets: list[tuple[_TensorMetadata | None, ...]] = []
        for side, old in enumerate((old_a, old_b)):
            if len(old) == 1 and len(views[side]) > 1:
                old = old * len(views[side])
            regions: list[_TensorMetadata | None] = []
            for i, view in enumerate(views[side]):
                factor = old[i]
                if factor is None:
                    regions.append(None)
                    continue
                shape = [min(n, m) for n, m in zip(view.shape, factor.shape)]
                # Fully sharded column A uses a max-rank-sized partition, so
                # a loaded rank smaller than max_lora_rank can leave one empty.
                if (
                    side == 0
                    and (
                        module.fully_sharded
                        if isinstance(module, FusedMoEWithLoRA)
                        else getattr(
                            module, "lora_config", self.lora_config
                        ).fully_sharded_loras
                    )
                    and view.shape[-2] < max_rank
                ):
                    shape[-2] = max(
                        0,
                        min(
                            view.shape[-2],
                            factor.shape[-2] - module.tp_rank * view.shape[-2],
                        ),
                    )
                if isinstance(module, FusedMoEWithLoRA):
                    if side == 0 and i == 1:
                        shape[-1] = min(shape[-1], module._tp_shard_size)
                    elif side == 1 and i != 1:
                        if isinstance(module, FusedMoE3DWithLoRA):
                            # Preserve a padding gap between gate and up. A 4D
                            # view represents both halves without stack/cat.
                            if (
                                module.tp_size > 1
                                and module._base_model != "GptOssForCausalLM"
                            ):
                                half = module.intermediate_size_per_partition
                                view = view.unflatten(1, (2, half))
                                shape = [shape[0], 2, module._tp_shard_size, shape[-1]]
                            else:
                                shape[-2] = min(shape[-2], 2 * module._tp_shard_size)
                        else:
                            shape[-2] = min(shape[-2], module._tp_shard_size)
                region = view[tuple(slice(0, n) for n in shape)]
                regions.append(
                    _describe_tensor(region, region.device, destination=True)
                )
            targets.append(tuple(regions))
        return targets[0], targets[1]

    def update_adapter_weights(
        self, adapter_id: int, weights: LoRAWeightMapping
    ) -> None:
        """Overwrite selected GPU factors of an active, pinned adapter.

        Pass module names and (A, B) GPU tensors in this worker's TP/EP
        layout, with the loaded rank and scaling already folded in.
        Packed modules take one entry per physical slice. Omitted modules
        and None factors keep their current values. The tensors can change
        on every call and must not overlap any selected destination.

        Call between forwards, outside CUDA graph capture. The caller orders
        producer and consumer streams and invalidates affected prefix-cache
        entries. This update only changes the resident GPU weights.
        """
        lora_model = self.get_adapter(adapter_id)
        if lora_model is None:
            raise ValueError(f"LoRA {adapter_id} is not registered")
        index = self._get_adapter_slot(adapter_id)
        if index is None or adapter_id not in self._active_adapters.pinned_items:
            raise ValueError(
                f"LoRA {adapter_id} must be active and pinned in a GPU slot"
            )
        destinations: list[_TensorMetadata] = []
        sources: list[torch.Tensor] = []
        # These views describe the loaded layout, which stays fixed until the
        # adapter leaves its slot. Only caller-supplied factors change per probe.
        target_cache = self._slot_update_targets.setdefault(adapter_id, {})
        for module_name, (lora_a, lora_b) in weights.items():
            targets = target_cache.get(module_name)
            if targets is None:
                if self._on_another_pp_rank(module_name):
                    continue
                module = self._lookup_module(module_name)
                cached = self._get_lora_layer_weights(lora_model, module_name)
                if cached is None:
                    raise ValueError(
                        f"LoRA {adapter_id} has no weights for {module_name}"
                    )
                targets = self._adapter_update_targets(module, index, cached)
                target_cache[module_name] = targets
            for kind, factors, regions in zip("AB", (lora_a, lora_b), targets):
                if factors is None:
                    continue
                if isinstance(factors, torch.Tensor) and len(regions) == 1:
                    target = regions[0]
                    if target is None:
                        raise ValueError(
                            f"{module_name} slice 0 {kind}: no loaded factor"
                        )
                    if len(target.shape) != 4:
                        destinations.append(target)
                        sources.append(factors)
                        continue
                new = _as_slices(factors, len(regions))
                if len(new) != len(regions):
                    raise ValueError(
                        f"{module_name}: expected {len(regions)} {kind} LoRA slices, "
                        f"got {len(new)}"
                    )
                for i, (source, target) in enumerate(zip(new, regions)):
                    if source is None:
                        continue
                    if target is None:
                        raise ValueError(
                            f"{module_name} slice {i} {kind}: no loaded factor"
                        )
                    if not isinstance(source, torch.Tensor):
                        raise ValueError(
                            f"{module_name} slice {i} {kind}: "
                            "expected a GPU tensor or None"
                        )
                    if len(target.shape) == 4:
                        experts, halves, rows, rank = target.shape
                        if source.shape != (experts, halves * rows, rank):
                            raise ValueError(
                                f"{module_name} slice {i} {kind}: expected rank-local "
                                f"shape {(experts, halves * rows, rank)}, "
                                f"got {tuple(source.shape)}"
                            )
                        source = source.unflatten(1, (halves, rows))
                    destinations.append(target)
                    sources.append(source)
        with torch.inference_mode():
            copy_lora_slot_weights(destinations, sources)

    def _on_another_pp_rank(self, module_name: str) -> bool:
        """Whether `module_name` is under a layer this pipeline rank lacks.

        Lets one `update_adapter_weights` call carry the whole adapter to every
        worker while a misspelled name still fails.
        """
        module: nn.Module | None = self.model
        for part in module_name.split("."):
            module = getattr(module, part, None)
            if module is None:
                return False
            if isinstance(module, PPMissingLayer):
                return True
        return False

    def _lookup_module(self, module_name: str) -> BaseLayerWithLoRA:
        try:
            return self.modules[module_name]
        except KeyError:
            raise KeyError(
                f"{module_name!r} is not a LoRA module of this model"
            ) from None

    def _add_adapter(self, lora: LoRAModel):
        self._validate_moe_lora_format(lora)
        self._create_merged_loras_inplace(lora)
        self._registered_adapters[lora.id] = lora

    def pin_adapter(self, lora_id: int) -> bool:
        """Pin a LoRAModel in the manager cache."""
        raise NotImplementedError(
            "Pinning is not supported in LoRAModelManager. "
            "Use LRUCacheLoRAModelManager for pinning"
        )

    def _set_adapter_mapping(self, mapping: LoRAMapping) -> None:
        # Default to the main language model wrapper
        if not (self.supports_mm and self.supports_tower_connector_lora):
            target_prefix = (
                self.mm_mapping.language_model[0]
                if self.supports_mm
                else DEFAULT_LANGUAGE_WRAPPER_KEY
            )
        elif mapping.type == LoRAMappingType.TOWER and self.mm_mapping.tower_model:
            target_prefix = self.mm_mapping.tower_model[0]
        elif mapping.type == LoRAMappingType.CONNECTOR and self.mm_mapping.connector:
            target_prefix = self.mm_mapping.connector[0]
        else:
            target_prefix = self.mm_mapping.language_model[0]

        punica_wrapper = self._get_punica_wrapper(target_prefix)
        assert punica_wrapper is not None

        punica_wrapper.update_metadata(
            mapping,
            self.lora_index_to_id,
            self.lora_slots + 1,
            self.vocab_size,
        )

        if self._classification_head is not None:
            _, classification_head = self._classification_head
            if classification_head.punica_wrapper is punica_wrapper:
                classification_head.set_output_mapping(
                    tuple(
                        self.lora_index_to_id.index(lora_id) if lora_id > 0 else -1
                        for lora_id in mapping.prompt_mapping
                    )
                )

    def remove_all_adapters(self):
        """Remove all LoRAModels from the manager."""
        self._slot_update_targets.clear()
        self._registered_adapters.clear()
        self.lora_index_to_id = [None] * self.lora_slots
        self._active_adapters.clear()
        self._last_mapping = None
        self._last_slot_layout = None

    def _create_lora_modules(self):
        def _parent_module(module_name: str) -> str:
            # module name is a dot separated name.
            # for example:
            #  - given an input 'x.y.z' return 'x.y'
            #  - given an input 'x' return ''
            return module_name.rpartition(".")[0]

        wrapped_by_id: dict[int, BaseLayerWithLoRA] = {}
        # Layers that share a suffix with a LoRA layer but are not wrapped,
        # such as BERT's pooler.dense. Adapters with LoRA on them are refused.
        self.unsupported_lora_modules: set[str] = set()
        self.disabled_embedding_modules: set[str] = set()
        if (
            self.lora_config.target_modules is None
            and not self.lora_config.enable_embedding_modules
        ):
            # Use model declarations so every pipeline rank can check adapter
            # weights, even when the corresponding layer is on another rank.
            for module in self.model.modules():
                self.disabled_embedding_modules.update(
                    getattr(module, "embedding_modules", None) or ()
                )

        named_modules = list(self.model.named_modules(remove_duplicate=False))
        runners = [f"{n}." for n, m in named_modules if isinstance(m, MoERunner)]
        # MoERunner aliases block modules. Visit them last so that the block path,
        # which is what adapters target, is the one tracked in `self.modules`.
        named_modules.sort(key=lambda item: item[0].startswith(tuple(runners)))

        for module_name, module in named_modules:
            if isinstance(module, PPMissingLayer):
                continue
            if module_name.rsplit(".", 1)[-1] in self.disabled_embedding_modules:
                continue

            is_classifier_head = module_name in self.supported_modules_to_save

            # Rewire aliases of an already-wrapped module before any
            # target/supported filtering: an alias's attribute name may differ
            # from the adapter-visible name, so it would otherwise be skipped
            # by the filter below and silently bypass LoRA. Only the canonical
            # path stays in `self.modules`; tracking the alias would make
            # `activate_adapter` reset it and wipe the canonical weights.
            # `lm_head` is exempt so its branch still rewires
            # `logits_processor`.
            existing_wrapper = wrapped_by_id.get(id(module))
            if existing_wrapper is not None and "lm_head" not in module_name:
                parent = self.model.get_submodule(_parent_module(module_name))
                setattr(parent, module_name.rpartition(".")[-1], existing_wrapper)
                continue

            if isinstance(module, MoERunner):
                if not module.moe_config.is_lora_enabled:
                    if (
                        self.lora_config.target_modules is not None
                        and self._match_target_modules(module_name)
                    ):
                        raise ValueError(
                            f"LoRA targets {self.lora_config.target_modules} matched "
                            f"{module_name!r} during wrapping. To target the whole "
                            f"fused MoE layer, use {module.layer_name!r} or its "
                            "module suffix in --lora-target-modules."
                        )
                    continue
            elif self.lora_config.target_modules is None:
                if not is_supported_lora_module(
                    module_name,
                    module,
                    self.supported_lora_modules,
                ):
                    if (
                        module_name.rsplit(".", 1)[-1] in self.supported_lora_modules
                        and self._get_punica_wrapper(module_name) is not None
                    ):
                        self.unsupported_lora_modules.add(module_name)
                    continue
            elif not self._match_target_modules(module_name) and not is_classifier_head:
                # Full classification heads bypass the A/B LoRA target filter.
                continue

            punica_wrapper = self._get_punica_wrapper(module_name)
            if punica_wrapper is None:
                logger.warning(
                    "Regarding %s, no matching PunicaWrapper "
                    "is found; %s will be ignored.",
                    self.model.__class__.__name__,
                    module_name,
                )
                continue

            # TODO: Remove this restriction
            # peft error when generating LoRA adapter with "gate" module:
            # "Target module NemotronHTopkRouter() is not supported."
            # Working LoRA adapter was created using peft with:
            # LoraConfig(target_modules="all-linear", ...)
            if self._is_non_gated_moe and module_name.endswith("mixer.gate"):
                logger.debug_once(
                    "LoRA is not supported for non-gated MoE gate module."
                    " %s will be ignored.",
                    module_name,
                )
                continue

            parts = module_name.split(".")[-1]
            packed_moduled_lst = self.packed_modules_mapping.get(parts, [])
            if isinstance(module, MoERunner):
                # packed_moduled_lst is used here to just determine whether to
                # instantiate FusedMoE3DWithLoRA or FusedMoEWithLoRA, and the
                # difference between these two LoRA layers is whether the
                # LoRA weights of w1 and w3 have already been fused on disk.

                packed_moduled_lst = ["w13"] if self._is_3d_moe_model else ["w1", "w3"]
            if is_classifier_head:
                new_module = from_layer_classification(
                    module,
                    self.lora_slots,
                    self.lora_config,
                    self.model.config,
                    is_token_level=isinstance(self.model.pooler, TokenPooler),
                )
            else:
                new_module = from_layer(
                    module,
                    self.lora_slots,
                    self.lora_config,
                    packed_moduled_lst,
                    self.model.config,
                )
            new_module = replace_submodule(self.model, module_name, new_module)

            if is_classifier_head and isinstance(
                new_module, ClassificationHeadWithLoRA
            ):
                self.model.pooler.replace_classifier(new_module)
            if isinstance(new_module, BaseLayerWithLoRA):
                wrapped_by_id[id(module)] = new_module
                wrapped_by_id[id(new_module)] = new_module

            # (yard1): TODO make this more robust
            if "lm_head" in module_name:
                logits_processor_module_name = "logits_processor"
                parent_module = _parent_module(module_name)
                if parent_module:
                    logits_processor_module_name = (
                        f"{parent_module}.{logits_processor_module_name}"
                    )

                logits_processor_module = self.model.get_submodule(
                    logits_processor_module_name
                )

                new_module = replace_submodule(
                    self.model,
                    logits_processor_module_name,
                    from_layer_logits_processor(
                        logits_processor_module,
                        module,
                        self.lora_slots,
                        self.lora_config,
                        self.model.config,
                    ),
                )

            # Some matched modules can be unsupported by LoRA wrappers
            # (e.g. subclasses with specialized forward behavior).
            if not isinstance(new_module, BaseLayerWithLoRA):
                error_msg = (
                    "LoRA target module "
                    f"{module_name} ({type(module).__name__}) matched the "
                    "deployment configuration but could not be wrapped by any "
                    "LoRA layer implementation."
                )
                if self.lora_config.target_modules is not None:
                    raise ValueError(
                        f"{error_msg} target_modules="
                        f"{sorted(self.lora_config.target_modules)}"
                    )
                logger.warning_once("%s It will be ignored.", error_msg)
                continue
            self.register_module(module_name, new_module)

            self._register_packed_modules(module_name, module)
            # All lora layers share the same punica_wrapper based on reference.
            new_module.set_mapping(punica_wrapper)

    def register_module(self, module_name: str, module: "BaseLayerWithLoRA"):
        assert isinstance(module, BaseLayerWithLoRA), (
            f"Module {module_name} must be a BaseLayerWithLoRA instance, "
            f"got {type(module)}"
        )
        self.modules[module_name] = module

    @staticmethod
    def _pad_lora_pairs_to_triplets(
        loras: list[LoRALayerWeights | None],
    ) -> list[LoRALayerWeights | None]:
        """Pad LoRA weight pairs to triplets for non-gated MoE.

        For non-gated MoE, each expert has 2 entries (w1, w2) that need to be
        padded to triplets (w1, w2, None) to match pack_moe expectations.
        """
        assert len(loras) % 2 == 0, "Expected pairs of LoRA weights for non-gated MoE."
        padded: list[LoRALayerWeights | None] = []
        for i in range(0, len(loras), 2):
            padded.extend(loras[i : i + 2])
            padded.append(None)
        return padded

    def create_dummy_lora(
        self,
        lora_id: int,
        rank: int,
        embedding_modules: dict[str, str] | None = None,
    ) -> LoRAModel:
        """Create zero-initialized LoRAModel for warmup."""
        model = LoRAModel(lora_id, rank, {})
        # Not named_modules(): the lm_head wrapper is registered as `lm_head`
        # but mounted at `logits_processor`.
        for module_name, module in self.modules.items():
            if not is_supported_lora_module(
                module_name, module, self.supported_lora_modules
            ) or (
                not isinstance(module, FusedMoEWithLoRA)
                and not self._match_target_modules(module_name)
            ):
                continue
            parts = module_name.split(".")
            if module_name not in self.packed_modules:
                assert embedding_modules is not None
                if parts[-1] in embedding_modules:
                    # Special-case lm_head: wrapped by LogitsProcessorWithLoRA.
                    # LoRA input dim is hidden_size, output dim is vocab size.
                    # LogitsProcessorWithLoRA handles extra vocab size directly.
                    if parts[-1] == "lm_head":
                        input_dim = module.lora_a_stacked[0].shape[-1]
                        output_dim = module.lora_b_stacked[0].shape[-2]
                    else:
                        input_dim = (
                            module.base_layer.org_vocab_size
                            if hasattr(module.base_layer, "org_vocab_size")
                            else module.base_layer.weight.shape[1]
                        )
                        output_dim = (
                            module.base_layer.embedding_dim
                            if hasattr(module.base_layer, "embedding_dim")
                            else module.base_layer.weight.shape[0]
                        )
                    lora = LoRALayerWeights.create_dummy_lora_weights(
                        module_name,
                        input_dim,
                        output_dim,
                        rank,
                        module.lora_a_stacked[0].dtype,
                        "cpu",
                    )
                    model.loras[module_name] = lora
                elif module.__class__.__name__ == "FusedMoE3DWithLoRA":
                    # Case for 3D moe model, sized by global experts for EP
                    # w2
                    lora = LoRALayerWeights.create_dummy_lora_weights(
                        module_name,
                        module.w2_input_size,
                        module.w2_output_size,
                        rank * module.global_num_experts,  # rank*num_experts
                        module.w2_lora_a_stacked[0].dtype,
                        "cpu",
                    )
                    model.loras[module_name] = lora
                    # w13
                    lora = LoRALayerWeights.create_dummy_lora_weights(
                        module_name,
                        module.w13_input_size,
                        module.w13_output_size,
                        rank * module.global_num_experts,  # rank*num_experts
                        module.w13_lora_a_stacked[0].dtype,
                        "cpu",
                    )
                    model.loras[module_name + ".base_layer"] = lora
                else:
                    lora = LoRALayerWeights.create_dummy_lora_weights(
                        module_name,
                        module.lora_a_stacked[0].shape[-1],
                        module.lora_b_stacked[0].shape[-2],
                        rank,
                        module.lora_a_stacked[0].dtype,
                        "cpu",
                    )
                    model.loras[module_name] = lora
            else:
                parts = module_name.split(".")
                replacements = self.packed_modules_mapping[parts[-1]]
                n_slices = getattr(module, "n_slices", len(replacements))
                if module.__class__.__name__ == "FusedMoEWithLoRA":
                    replacements = replacements[
                        : len(module.lora_a_stacked) // self.lora_slots
                    ]
                subloras: list[LoRALayerWeights | None] = []
                # HACK: overrides replacements for qkvz = qkv + z case.
                # Any better methods to handle this case?
                if n_slices != len(replacements):
                    replacements = [f"slice_{i}" for i in range(n_slices)]
                for i, r in enumerate(replacements):
                    lora = LoRALayerWeights.create_dummy_lora_weights(
                        module_name + "." + r,
                        module.lora_a_stacked[i].shape[-1],
                        module.lora_b_stacked[i].shape[-2],
                        rank,
                        module.lora_a_stacked[i].dtype,
                        "cpu",
                    )
                    subloras.append(lora)
                if module.__class__.__name__ == "FusedMoEWithLoRA":
                    # For non-gated MoE, pad subloras to 3 elements per expert
                    # to match pack_moe expectations (w1, w2, None for w3)
                    if self._is_non_gated_moe and len(subloras) > 0:
                        subloras = self._pad_lora_pairs_to_triplets(subloras)
                    lora = PackedLoRALayerWeights.pack_moe(
                        subloras, module_name, is_non_gated_moe=self._is_non_gated_moe
                    )
                else:
                    lora = PackedLoRALayerWeights.pack(subloras)
                model.loras[module_name] = lora
        return model

    def get_dummy_lora_warmup_rank(self, default_rank: int) -> int:
        """Return a dummy LoRA rank compatible with wrapped modules.

        Dummy LoRAs keep warmup memory low by using a small rank. Fully
        sharded MoE wrappers additionally require the dummy rank to be divisible
        by tensor parallel size because they shard W13 along the rank axis.
        """
        max_rank: int = self.lora_config.max_lora_rank
        expert_rank = self.lora_config.max_expert_lora_rank
        if expert_rank is not None and any(
            isinstance(module, FusedMoEWithLoRA) for module in self.modules.values()
        ):
            max_rank = expert_rank
            default_rank = min(default_rank, max_rank)

        if not self.lora_config.fully_sharded_loras:
            return default_rank

        required_multiple = 1
        for module in self.modules.values():
            if not getattr(module, "fully_sharded", False):
                continue
            required_multiple = math.lcm(required_multiple, module.tp_size)

        if required_multiple == 1 or default_rank % required_multiple == 0:
            return default_rank

        adjusted_rank = (
            (default_rank + required_multiple - 1) // required_multiple
        ) * required_multiple
        if adjusted_rank > max_rank:
            raise ValueError(
                "Unable to choose a dummy LoRA warmup rank compatible with "
                "fully sharded MoE modules: "
                f"default_rank={default_rank}, "
                f"required_multiple={required_multiple}, "
                f"slot rank limit={max_rank}"
            )
        return adjusted_rank

    def _match_target_modules(self, module_name: str) -> bool:
        """Check if a module passes the deployment-time target filter.

        Args:
            module_name: Full dot-separated module name (e.g.,
                "model.layers.0.self_attn.o_proj")

        Returns:
            True if the module passes the filter, False otherwise.

        """
        return is_in_target_modules(
            module_name,
            self.lora_config.target_modules,
            self.packed_modules_mapping,
        )

    def _get_punica_wrapper(self, module_name: str) -> PunicaWrapperBase | None:
        """Determine whether this module supports LoRA and which wrapper to use."""
        # For language model (early return)
        if not self.supports_mm:
            return self.punica_wrapper_mapping[DEFAULT_LANGUAGE_WRAPPER_KEY]

        if module_name in self.supported_modules_to_save:
            lm_wrapper = self.punica_wrapper_mapping.get(
                self.mm_mapping.language_model[0]
            )
            return lm_wrapper

        # For multimodal model
        # NOTE Sort by prefix length (descending) to match the longest prefix first
        # e.g., 'visual.merger' should match 'visual.merger' instead of 'visual.'
        for prefix in sorted(self.punica_wrapper_mapping.keys(), key=len, reverse=True):
            if module_name.startswith(prefix):
                return self.punica_wrapper_mapping[prefix]

        return None

    def _register_packed_modules(
        self, module_full_name: str, module: nn.Module
    ) -> None:
        parts = module_full_name.split(".")
        module_name = parts[-1]
        # A base layer may set `lora_packed_modules` to override the leaf-name
        # mapping for that layer only, e.g. Gemma4 k_eq_v layers pack
        # [q_proj, k_proj, k_proj].
        replacements = getattr(
            module, "lora_packed_modules", None
        ) or self.packed_modules_mapping.get(module_name, [])
        # When replacements is less than or equal to 1, it indicates that this
        # module is not a packed module.
        if len(replacements) <= 1:
            return
        prefix = ".".join(parts[:-1])
        self.packed_modules[module_full_name] = [
            prefix + "." + r if prefix else r for r in replacements
        ]

    def _create_merged_loras_inplace(self, lora_model: LoRAModel) -> None:
        for module_name, new_module_names in self.packed_modules.items():
            # For 2D RoutedExperts modules with EP, narrow the per-expert
            # sub-module list to this rank's owned experts so pack_moe
            # produces a tensor sized to local_num_experts directly.
            packed_module_names = new_module_names
            if module_name.endswith(".experts"):
                new_module_names = self._restrict_to_local_experts(
                    module_name, new_module_names
                )
            replacement_loras: list[LoRALayerWeights | None] = []
            has_replacement = False
            for r in new_module_names:
                lora = self._get_lora_layer_weights(lora_model, r)
                replacement_loras.append(lora)
                if lora:
                    has_replacement = True
            if not has_replacement:
                continue
            for i in range(len(replacement_loras)):
                if replacement_loras[i]:
                    continue
                replacement_loras[i] = None
            # HACK Temporary solution for the pool model.
            if self.is_pooling_model and not lora_model.check_lora_name(module_name):
                replaced_module_name = module_name.removeprefix("model.")
                if lora_model.check_lora_name(replaced_module_name):
                    module_name = replaced_module_name
            if module_name.endswith(".experts"):
                if self._enable_moe_shared_loras:
                    lora_model.loras[module_name] = (
                        PackedLoRALayerWeights.pack_moe_stacked(
                            replacement_loras,
                            module_name,
                        )
                    )
                    self._pop_lora_weights(lora_model, packed_module_names)
                    continue
                if self._is_non_gated_moe and len(replacement_loras) > 0:
                    replacement_loras = self._pad_lora_pairs_to_triplets(
                        replacement_loras
                    )
                lora_model.loras[module_name] = PackedLoRALayerWeights.pack_moe(
                    replacement_loras,
                    module_name,
                    is_non_gated_moe=self._is_non_gated_moe,
                )
            else:
                lora_model.loras[module_name] = PackedLoRALayerWeights.pack(
                    replacement_loras
                )
            # Drop every candidate sub-module, including non-local expert
            # entries that were loaded but did not contribute to the
            # packed result. Without this they would keep extra CPU
            # memory alive after pack_moe.
            self._pop_lora_weights(lora_model, packed_module_names)

        for lora in lora_model.loras.values():
            lora.optimize()

        for module_name, module in self.modules.items():
            if isinstance(module, FusedMoE3DWithLoRA):
                self._stack_moe_lora_weights(lora_model, module, module_name)
            elif isinstance(module, FusedMoEWithLoRA):
                # When mixed mode is enabled the universal 2D wrapper has to
                # absorb both 2D and 3D-format adapters. 3D-format adapters
                # need to be split into per-(w1, w2, w3) tensors before the
                # 2D set_lora can copy them into the stacked buffers.
                if self._enable_mixed_moe_lora_format and getattr(
                    lora_model, "is_3d_lora_weight", False
                ):
                    self._convert_3d_to_2d_moe_lora(lora_model, module, module_name)
                else:
                    self._slice_moe_lora_ep(lora_model, module, module_name)

            if self.lora_config.max_expert_lora_rank is not None and isinstance(
                module, FusedMoEWithLoRA
            ):
                weights = self._get_lora_layer_weights(lora_model, module_name)
                if weights is None:
                    continue
                ranks: list[int] = []
                for factors, axis in ((weights.lora_a, -2), (weights.lora_b, -1)):
                    tensors = factors if isinstance(factors, list) else [factors]
                    ranks.extend(t.shape[axis] for t in tensors if t is not None)
                adapter_rank = max(ranks, default=0)
                slot_rank = module.expert_lora_slot_rank
                if adapter_rank > slot_rank:
                    raise ValueError(
                        f"LoRA adapter {lora_model.id}: {module_name} has rank "
                        f"{adapter_rank}, above the MoE expert LoRA slot rank "
                        f"{slot_rank} (max_expert_lora_rank)."
                    )

        first_lora: LoRALayerWeights = next(iter(lora_model.loras.values()))
        assert first_lora.lora_a is not None
        if isinstance(first_lora.lora_a, list):
            lora_device = next(t for t in first_lora.lora_a if t is not None).device
        else:
            lora_device = first_lora.lora_a.device
        # Execute pin_memory after LoRA weight merging, mainly because:
        # 1. Some MoE models have a large number of LoRA weights. If we
        # perform # pin_memory immediately after loading weights, the
        # overhead is significant.
        # 2. The weight packing above (e.g., pack_moe) may invalidate the
        # pin_memory allocation, so we execute it after packing.

        pin_memory = str(lora_device) == "cpu" and PIN_MEMORY
        if pin_memory:
            for lora in lora_model.loras.values():
                if isinstance(lora.lora_a, list):
                    for index in range(len(lora.lora_a)):
                        if lora.lora_a[index] is None:
                            continue
                        lora.lora_a[index] = lora.lora_a[index].pin_memory()
                        lora.lora_b[index] = lora.lora_b[index].pin_memory()
                else:
                    lora.lora_a = lora.lora_a.pin_memory()
                    lora.lora_b = lora.lora_b.pin_memory()

            if lora_model.modules_to_save:
                for full_module in lora_model.modules_to_save.values():
                    full_module.pin_memory()

    def _stack_moe_lora_weights(
        self, lora_model: LoRAModel, module: FusedMoE3DWithLoRA, module_name: str
    ):
        module_lora = self._get_lora_layer_weights(lora_model, module_name)

        # Note (gnovack) - If MOE lora weights are not split into
        # num_experts chunks, we split them here
        if module_lora and torch.is_tensor(module_lora.lora_a):
            # Handle PEFT file format where experts.base_layer is the
            # gate_up_proj and experts is the down_proj
            gate_up_proj_lora = self._get_lora_layer_weights(
                lora_model, module_name + ".base_layer"
            )
            down_proj_lora = module_lora
            # FIXME Edge case where LoRA is not added to gate_up_proj
            # or down_proj
            assert gate_up_proj_lora is not None
            assert down_proj_lora is not None
            if self._is_3d_moe_model:
                local_num_experts = module.w13_lora_a_stacked[0].shape[1]
                # The checkpoint holds weights for all global experts, but
                # each EP rank owns only local_num_experts. Reshape against
                # the adapter's actual expert count, then slice this rank's
                # owned expert range before it gets copied into the local
                # stacked buffer. For non-EP (local == global) this is a
                # no-op slice.
                global_num_experts = module.global_num_experts
                ep_rank = module.ep_rank
                expert_start = ep_rank * local_num_experts
                expert_end = expert_start + local_num_experts

                # (num_experts,rank,input_size)
                gate_up_proj_lora.lora_a = gate_up_proj_lora.lora_a.reshape(
                    global_num_experts, -1, gate_up_proj_lora.lora_a.shape[-1]
                )[expert_start:expert_end].contiguous()
                down_proj_lora.lora_a = down_proj_lora.lora_a.reshape(
                    global_num_experts, -1, down_proj_lora.lora_a.shape[-1]
                )[expert_start:expert_end].contiguous()

                # (output_size,rank,num_experts)
                gate_up_proj_lora.lora_b = gate_up_proj_lora.lora_b.reshape(
                    gate_up_proj_lora.lora_b.shape[0], -1, global_num_experts
                )[..., expert_start:expert_end]
                down_proj_lora.lora_b = down_proj_lora.lora_b.reshape(
                    down_proj_lora.lora_b.shape[0], -1, global_num_experts
                )[..., expert_start:expert_end]

                # (num_experts,output_size,rank)
                gate_up_proj_lora.lora_b = gate_up_proj_lora.lora_b.permute(
                    2, 0, 1
                ).contiguous()
                down_proj_lora.lora_b = down_proj_lora.lora_b.permute(
                    2, 0, 1
                ).contiguous()

                module_lora.lora_a = [
                    gate_up_proj_lora.lora_a,
                    down_proj_lora.lora_a,
                ]
                module_lora.lora_b = [
                    gate_up_proj_lora.lora_b,
                    down_proj_lora.lora_b,
                ]
                # Avoid pinning the gate_up tensors twice
                lora_model.loras.pop(module_name + ".base_layer", None)
            else:
                # Some 3D MoE models haven't added the `is_3d_moe_weight`
                # attribute yet, so fallback here
                num_experts = module_lora.lora_a.shape[0] // module_lora.rank

                gate_proj_a = gate_up_proj_lora.lora_a.chunk(num_experts, dim=0)
                up_proj_a = gate_up_proj_lora.lora_a.chunk(num_experts, dim=0)

                gate_proj_b = gate_up_proj_lora.lora_b[::2, ...].chunk(
                    num_experts, dim=-1
                )
                up_proj_b = gate_up_proj_lora.lora_b[1::2, ...].chunk(
                    num_experts, dim=-1
                )

                down_proj_a = down_proj_lora.lora_a.chunk(num_experts, dim=0)
                down_proj_b = down_proj_lora.lora_b.chunk(num_experts, dim=-1)

                lora_a = []
                lora_b = []
                for i in range(num_experts):
                    lora_a.append(gate_proj_a[i])
                    lora_a.append(down_proj_a[i])
                    lora_a.append(up_proj_a[i])

                    lora_b.append(gate_proj_b[i])
                    lora_b.append(down_proj_b[i])
                    lora_b.append(up_proj_b[i])

                module_lora.lora_a = lora_a
                module_lora.lora_b = lora_b

    def _convert_3d_to_2d_moe_lora(
        self,
        lora_model: LoRAModel,
        module: FusedMoEWithLoRA,
        module_name: str,
    ) -> None:
        """Convert a 3D-format MoE LoRA checkpoint into the 2D pack layout
        that `FusedMoEWithLoRA.set_lora` expects.

        On disk the 3D PEFT layout stores two flat tensor pairs per layer:
          - `{module}.base_layer.lora_{A,B}`: gate_up_proj, with shapes
                `(rank * num_experts, hidden)` / `(intermediate * 2,
                rank * num_experts)`
          - `{module}.lora_{A,B}`: down_proj, with shapes
                `(rank * num_experts, intermediate)` / `(hidden,
                rank * num_experts)`
        The 2D wrapper expects three stacked per-expert tensors,
        `[w1, w2, w3]`, with `(num_experts, rank, in)` for lora_a and
        `(num_experts, out, rank)` for lora_b. In the 3D layout w1
        (gate_proj) and w3 (up_proj) share the rank-r intermediate
        representation, so both halves use the same lora_a tensor.

        Only invoked when `enable_mixed_moe_lora_format=True` and the
        source LoRARequest declares `is_3d_lora_weight=True`.
        """
        gate_up_proj_lora = self._get_lora_layer_weights(
            lora_model, module_name + ".base_layer"
        )
        down_proj_lora = self._get_lora_layer_weights(lora_model, module_name)
        if gate_up_proj_lora is None or down_proj_lora is None:
            # Either the adapter omits the experts entirely or the file
            # layout differs from what this path supports; leave the entry
            # untouched so set_lora can raise a clear error if needed.
            return

        local_num_experts = module.local_num_experts
        global_num_experts = module.global_num_experts
        ep_rank = module.ep_rank
        expert_start = ep_rank * local_num_experts
        expert_end = expert_start + local_num_experts

        # Reshape and EP-slice into per-expert 3D tensors. This mirrors
        # `_stack_moe_lora_weights`; for non-EP runs the slice is a no-op.
        gate_up_a = gate_up_proj_lora.lora_a.reshape(
            global_num_experts, -1, gate_up_proj_lora.lora_a.shape[-1]
        )[expert_start:expert_end].contiguous()
        gate_up_b = (
            gate_up_proj_lora.lora_b.reshape(
                gate_up_proj_lora.lora_b.shape[0], -1, global_num_experts
            )[..., expert_start:expert_end]
            .permute(2, 0, 1)
            .contiguous()
        )
        down_a = down_proj_lora.lora_a.reshape(
            global_num_experts, -1, down_proj_lora.lora_a.shape[-1]
        )[expert_start:expert_end].contiguous()
        down_b = (
            down_proj_lora.lora_b.reshape(
                down_proj_lora.lora_b.shape[0], -1, global_num_experts
            )[..., expert_start:expert_end]
            .permute(2, 0, 1)
            .contiguous()
        )

        # Split the fused gate_up_proj output dim into separate w1 / w3
        # halves. GPT-OSS interleaves them along the output dim, all other
        # 3D MoE checkpoints we know about concatenate them.
        intermediate_x2 = gate_up_b.shape[1]
        if intermediate_x2 % 2 != 0:
            raise ValueError(
                "Expected gate_up_proj LoRA-B output dim to be 2 * intermediate, "
                f"got {intermediate_x2}."
            )
        intermediate = intermediate_x2 // 2
        base_arch = self.model.config.architectures[0]
        if base_arch == "GptOssForCausalLM":
            w1_b = gate_up_b[:, ::2, :].contiguous()
            w3_b = gate_up_b[:, 1::2, :].contiguous()
        else:
            w1_b = gate_up_b[:, :intermediate, :].contiguous()
            w3_b = gate_up_b[:, intermediate:, :].contiguous()

        # In the 3D layout w1 and w3 share the same rank-r mid
        # representation, so they reuse the same lora_a tensor. The 2D
        # wrapper's set_lora copies whatever it gets here into independent
        # per-slice buffers, so the sharing is purely a CPU-side memory
        # optimization and does not affect numerics.
        down_proj_lora.lora_a = [gate_up_a, down_a, gate_up_a]
        down_proj_lora.lora_b = [w1_b, down_b, w3_b]
        # Drop the redundant base_layer entry to avoid double pin_memory
        # and to keep the activation path looking up only the wrapper key.
        self._pop_lora_weights(lora_model, [module_name + ".base_layer"])

    def _slice_moe_lora_ep(
        self,
        lora_model: LoRAModel,
        module: FusedMoEWithLoRA,
        module_name: str,
    ) -> None:
        """Slice cached LoRA tensors down to this rank's local experts.

        Shared factors have expert dimension one and remain available on every
        rank. Per-expert factors are narrowed to the local expert block.
        """
        if not module.use_ep:
            return
        module_lora = self._get_lora_layer_weights(lora_model, module_name)
        if module_lora is None or not isinstance(module_lora.lora_a, list):
            return

        local_num_experts = module.local_num_experts
        global_num_experts = module.global_num_experts
        ep_rank = module.ep_rank
        expert_start = ep_rank * local_num_experts
        expert_end = expert_start + local_num_experts

        def _slice_local(t: torch.Tensor | None) -> torch.Tensor | None:
            if t is not None and t.shape[0] == global_num_experts:
                return t[expert_start:expert_end].contiguous()
            return t

        module_lora.lora_a = [_slice_local(a) for a in module_lora.lora_a]
        module_lora.lora_b = [_slice_local(b) for b in module_lora.lora_b]

    def _restrict_to_local_experts(
        self, module_name: str, new_module_names: list[str]
    ) -> list[str]:
        """Narrow a flat expert-major sub-module list to this rank's experts.

        `new_module_names` is produced by
        `fused_moe_make_expert_params_mapping` and is ordered
        `[e=0,w1, e=0,w2, e=0,w3, e=1,w1, ...]` (non-gated MoE has 2
        entries per expert instead of 3). When the module is a 2D
        `FusedMoEWithLoRA` with EP enabled, we slice the list to the
        contiguous block of experts owned by this rank so the downstream
        `pack_moe` call only consumes local weights and produces a
        tensor sized to `local_num_experts` directly.

        Returns the original list unchanged for non-MoE modules, the 3D
        MoE path (handled separately by `_stack_moe_lora_weights`),
        modules without EP, or layouts we cannot cleanly partition.
        """
        module = self.modules.get(module_name)
        if not isinstance(module, FusedMoEWithLoRA):
            return new_module_names
        if isinstance(module, FusedMoE3DWithLoRA):
            return new_module_names
        if not getattr(module, "use_ep", False):
            return new_module_names
        global_num_experts = module.global_num_experts
        local_num_experts = module.local_num_experts
        ep_rank = module.ep_rank
        if global_num_experts <= 0 or len(new_module_names) % global_num_experts != 0:
            return new_module_names
        per_expert = len(new_module_names) // global_num_experts
        start = ep_rank * local_num_experts * per_expert
        end = start + local_num_experts * per_expert
        return new_module_names[start:end]

    def _build_moe_ep_load_spec(self) -> MoEEPLoadSpec | None:
        """Per-rank slicing metadata for 2D RoutedEXperts LoRA modules."""
        if not self._use_ep or not self._is_moe:
            return None
        module = next(
            (
                m
                for m in self.modules.values()
                if isinstance(m, FusedMoEWithLoRA)
                and not isinstance(m, FusedMoE3DWithLoRA)
            ),
            None,
        )
        if module is None:
            return None
        return MoEEPLoadSpec(
            ep_rank=module.ep_rank,
            local_num_experts=module.local_num_experts,
            global_num_experts=module.global_num_experts,
        )

    def _get_lora_layer_weights(
        self, lora_model: LoRAModel, module_name: str
    ) -> LoRALayerWeights | None:
        org_module_name = module_name
        if self.is_pooling_model and not lora_model.check_lora_name(module_name):
            # If it's a pool model, and the layer name is not found,
            # remove the prefix 'model.' and search again.
            stripped_name = module_name.removeprefix("model.")
            if lora_model.check_lora_name(stripped_name):
                org_module_name = stripped_name
                logger.info_once(
                    "For the pool model, successfully loaded the LoRA weights "
                    "after removing the prefix 'model.'."
                )
        if not lora_model.check_lora_name(org_module_name):
            text_name = self._get_text_lora_name(lora_model, module_name)
            if text_name is not None:
                org_module_name = text_name
        return lora_model.get_lora(org_module_name)

    def warn_disabled_embedding_modules(self, lora_model: LoRAModel) -> None:
        if not self.disabled_embedding_modules:
            return
        disabled = self.disabled_embedding_modules.intersection(
            name.rsplit(".", 1)[-1] for name in lora_model.loras
        )
        if disabled:
            logger.warning_once(
                "Ignoring weights for disabled embedding modules in LoRA adapter "
                "ID %d: %s. Enable them with --enable-lora-embedding-modules.",
                lora_model.id,
                ", ".join(sorted(disabled)),
            )

    def _pop_lora_weights(self, lora_model: LoRAModel, module_names: list[str]) -> None:
        for module in module_names:
            lora_model.loras.pop(module, None)
            if text_name := self._get_text_lora_name(lora_model, module):
                lora_model.loras.pop(text_name)

    def _get_text_lora_name(
        self, lora_model: LoRAModel, module_name: str
    ) -> str | None:
        for name in self._get_text_lora_names(module_name):
            if lora_model.check_lora_name(name):
                logger.info_once(
                    "Loaded text-only LoRA weights for the language model of a "
                    "multimodal model."
                )
                return name
        return None

    def _get_text_lora_names(self, module_name: str) -> list[str]:
        """Names a text-only adapter uses for a language-model module.

        Adapters trained on the text-only `*ForCausalLM` (e.g. PEFT on
        `Qwen3_5ForCausalLM`) name modules `model.layers.*` / `lm_head`, while
        multimodal wrappers mount the language model under a prefix such as
        `language_model.` or `llm.`. If the prefix holds a `*ForCausalLM`, the
        text name is the remainder; if it holds a bare decoder, it is the
        remainder under `model.`.
        """
        if not getattr(self, "supports_mm", False):
            return []
        lm_prefix = self.mm_mapping.language_model[0].rstrip(".") + "."
        if not module_name.startswith(lm_prefix):
            return []
        name = module_name.removeprefix(lm_prefix)
        if name.startswith(("model.", "lm_head")):
            return [name]
        return [f"model.{name}", name]

    def _get_module_to_save_weights(
        self, lora_model: LoRAModel, module_name: str
    ) -> LoRAFullModuleWeights | None:
        weights = lora_model.get_module_to_save(module_name)
        if weights is not None:
            return weights

        unprefixed_module_name = module_name.removeprefix("model.")
        weights = lora_model.get_module_to_save(unprefixed_module_name)
        if weights is not None and unprefixed_module_name != module_name:
            logger.info_once(
                "For the pool model, successfully loaded the full module weights "
                "after removing the prefix 'model.'."
            )
        return weights

    def _validate_moe_lora_format(self, lora_model: LoRAModel) -> None:
        if self._enable_mixed_moe_lora_format and getattr(
            lora_model, "is_3d_lora_weight", False
        ):
            return
        for module_name, module in self.modules.items():
            if not isinstance(module, FusedMoEWithLoRA) or isinstance(
                module, FusedMoE3DWithLoRA
            ):
                continue
            module_lora = self._get_lora_layer_weights(lora_model, module_name)
            if module_lora is not None and torch.is_tensor(module_lora.lora_a):
                raise ValueError(
                    f"LoRA adapter {lora_model.id} contains fused 3D MoE weights "
                    f"for {module_name!r}, but the model uses a 2D MoE LoRA "
                    "wrapper. Start the engine with "
                    "enable_mixed_moe_lora_format=True "
                    "(--enable-mixed-moe-lora-format) and set "
                    "is_3d_lora_weight=True on the LoRA request."
                )

    def _validate_classification_head_lora(self, lora_model: LoRAModel) -> None:
        if self._classification_head is None:
            if not lora_model.modules_to_save:
                return
            saved_module_name = next(iter(lora_model.modules_to_save))
            raise ValueError(
                f"Cannot load full module {saved_module_name!r}: the model does "
                "not expose a unique classification head."
            )

        module_name, wrapper = self._classification_head
        full_module = self._get_module_to_save_weights(lora_model, module_name)
        head_lora = self._get_lora_layer_weights(lora_model, module_name)
        has_head_weights = full_module is not None or head_lora is not None

        # DispatchPooler does not replace the classifier in its token branch.
        if (
            self._pooling_task == "token_classify"
            and isinstance(wrapper, ClassificationHeadWithLoRA)
            and has_head_weights
        ):
            raise ValueError(
                f"Classification head {module_name!r} uses request routing; "
                "token_classify requires a token-routed classification head."
            )

        if not lora_model.modules_to_save:
            return
        saved_module_name = next(iter(lora_model.modules_to_save))
        if full_module is None:
            raise ValueError(
                f"Full module {saved_module_name!r} does not match the model's "
                f"classification head {module_name!r}."
            )

        received_weight_shape = tuple(full_module.weight.shape)
        if (
            full_module.weight.ndim != 2
            or full_module.weight.size(0) < 1
            or full_module.weight.size(0) > wrapper.max_lora_cls_labels
            or full_module.weight.size(1) != wrapper.input_size
        ):
            raise ValueError(
                f"Full module {saved_module_name!r} for {module_name!r} has "
                "an incompatible weight shape: expected "
                f"(1..{wrapper.max_lora_cls_labels}, {wrapper.input_size}), "
                f"received {received_weight_shape}."
            )

        if full_module.bias is None:
            return
        expected_bias_shape = (full_module.weight.size(0),)
        received_bias_shape = tuple(full_module.bias.shape)
        if received_bias_shape != expected_bias_shape:
            raise ValueError(
                f"Full module {saved_module_name!r} for {module_name!r} has "
                "an incompatible bias shape: expected "
                f"{expected_bias_shape}, received {received_bias_shape}."
            )

    def deactivate_adapter(self, adapter_id: int) -> bool:
        if adapter_id not in self._active_adapters:
            return False
        self._deactivate_adapter(adapter_id)
        self._active_adapters.pop(adapter_id, None)
        return True

    def add_adapter(self, adapter: LoRAModel) -> bool:
        logger.debug("Adding lora. Model id: %d, int id: %d", adapter.id, adapter.id)
        if adapter.id in self._registered_adapters:
            return False
        if len(self._registered_adapters) >= self.capacity:
            raise RuntimeError("No free adapter slots.")
        self._add_adapter(adapter)
        return True

    def set_adapter_mapping(self, mapping: LoRAMapping) -> None:
        # The punica metadata derives from the slot layout as well as the
        # mapping: an out-of-band add_lora() can LRU-evict and reassign slots
        # while the running batch, and thus the mapping, is unchanged.
        slot_layout = tuple(self.lora_index_to_id)
        if self._last_mapping != mapping or self._last_slot_layout != slot_layout:
            self._set_adapter_mapping(mapping)
            self._last_mapping = mapping
            self._last_slot_layout = slot_layout

    def remove_adapter(self, adapter_id: int) -> bool:
        self.deactivate_adapter(adapter_id)
        if adapter_id not in self._registered_adapters:
            return False
        self._registered_adapters.pop(adapter_id, None)
        return True

    def list_adapters(self) -> dict[int, LoRAModel]:
        return dict(self._registered_adapters.cache)

    def get_adapter(self, adapter_id: int) -> LoRAModel | None:
        return self._registered_adapters.get(adapter_id)


class LRUCacheLoRAModelManager(LoRAModelManager):
    """A model manager that manages multiple LoRAs with LRU cache."""

    def add_adapter(self, lora: LoRAModel) -> bool:
        """Add a LoRAModel to the manager."""
        logger.debug("Adding lora. Model id: %d, int id: %d", lora.id, lora.id)
        if lora.id not in self._registered_adapters:
            self._add_adapter(lora)
            was_added = True
        else:
            # We always touch to update the LRU cache order
            self._registered_adapters.touch(lora.id)
            was_added = False
        return was_added

    def activate_adapter(
        self,
        lora_id: int,
    ) -> bool:
        if (
            lora_id not in self._active_adapters
            and len(self._active_adapters) >= self.lora_slots
        ):
            self._active_adapters.remove_oldest()
        result = super().activate_adapter(lora_id)
        # We always touch to update the LRU cache order
        self._active_adapters.touch(lora_id)
        return result

    def remove_oldest_adapter(self) -> bool:
        if len(self._registered_adapters) > 0:
            self._registered_adapters.remove_oldest()
            return True
        return False

    def pin_adapter(self, lora_id: int) -> bool:
        """Pin a LoRAModel in the manager cache."""
        if lora_id not in self._registered_adapters:
            raise ValueError(f"Pinning failed. LoRA {lora_id} is not registered.")
        self._pin_lora_in_gpu_cache(lora_id)
        self._pin_lora_in_cpu_cache(lora_id)
        return True

    def _pin_lora_in_cpu_cache(self, lora_id: int):
        try:
            self._registered_adapters.pin(lora_id)
        except ValueError as err:
            raise ValueError(
                f"Pinning failed. LoRA {lora_id} is not registered."
            ) from err

    def _pin_lora_in_gpu_cache(self, lora_id: int):
        if lora_id not in self._active_adapters:
            # move lora to gpu if not already active
            self.activate_adapter(lora_id)

        self._active_adapters.pin(lora_id)


def create_lora_manager(
    model: SupportsLoRAModel,
    max_num_seqs: int,
    max_num_batched_tokens: int,
    vocab_size: int,
    lora_config: LoRAConfig,
    vllm_config: VllmConfig,
    device: torch.device,
    lora_manager_cls: type[LoRAModelManager] = LoRAModelManager,
    **kwargs,
) -> LoRAModelManager:
    """Create a LoRA adapter for a given model."""
    if not isinstance(model, SupportsLoRA):
        raise ValueError(f"Model {type(model)} is not supported for LoRA.")
    lora_manager = lora_manager_cls(
        model=model,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        vocab_size=vocab_size,
        lora_config=lora_config,
        vllm_config=vllm_config,
        device=device,
        **kwargs,
    )
    return lora_manager
