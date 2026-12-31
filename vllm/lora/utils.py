# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import copy
import os
from typing import TYPE_CHECKING

from huggingface_hub.utils import HfHubHTTPError, HFValidationError
from torch import nn
from transformers import PreTrainedConfig

from vllm import envs
from vllm.config.lora import LoRAConfig
from vllm.logger import init_logger

# being imported for _all_lora_classes below
from vllm.lora.layers import (
    BaseClassificationHeadWithLoRA,
    BaseLayerWithLoRA,
    ClassificationHeadWithLoRA,
    ColumnParallelLinearWithLoRA,
    ColumnParallelLinearWithShardedLoRA,
    DeepseekV4CompressorKVScoreWithLoRA,
    DeepseekV4GroupedWoAWithLoRA,
    FusedMoE3DWithLoRA,
    FusedMoEWithLoRA,
    Glm5NextIndexerWkWeightsWithLoRA,
    LogitsProcessorWithLoRA,
    MergedColumnParallelLinearVariableSliceWithLoRA,
    MergedColumnParallelLinearWithLoRA,
    MergedColumnParallelLinearWithShardedLoRA,
    MergedQKVParallelLinearWithLoRA,
    MergedQKVParallelLinearWithShardedLoRA,
    MLAKVBProjWithLoRA,
    MLAKVBProjWithShardedLoRA,
    MuseSparkQKVOGateWithLoRA,
    MuseSparkQKVOGateWithShardedLoRA,
    QKVParallelLinearWithLoRA,
    QKVParallelLinearWithShardedLoRA,
    ReplicatedLinearWithLoRA,
    RowParallelLinearWithLoRA,
    RowParallelLinearWithShardedLoRA,
    Step5FusedQKVIndexerWithLoRA,
    Step5SparseIndexerWWithLoRA,
    TokenClassificationHeadWithLoRA,
    VocabParallelEmbeddingWithLoRA,
)
from vllm.model_executor.custom_op import maybe_get_oot_by_class
from vllm.model_executor.layers.fused_moe import MoERunner
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.utils import get_moe_expert_mapping, get_packed_modules_mapping
from vllm.transformers_utils.repo_utils import hf_api

if TYPE_CHECKING:
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
    from vllm.model_executor.models.utils import WeightsMapper

logger = init_logger(__name__)


def get_captured_lora_counts(max_loras: int, specialize: bool) -> list[int]:
    """Returns num_active_loras values for cudagraph capture.

    When specialize=True: powers of 2 up to max_loras, plus max_loras + 1.
    When specialize=False: just [max_loras + 1].

    This is the single source of truth for LoRA capture cases.
    """
    if not specialize:
        return [max_loras + 1]

    return [
        n for n in range(1, max_loras + 2) if (n & (n - 1)) == 0 or n == max_loras + 1
    ]


_GLOBAL_LORA_ID = 0


def get_lora_id():
    global _GLOBAL_LORA_ID
    _GLOBAL_LORA_ID += 1
    return _GLOBAL_LORA_ID


# Order matters here: more specific wrappers must be checked before generic
# merged/column-parallel wrappers in from_layer().
_all_lora_classes: tuple[type[BaseLayerWithLoRA], ...] = (
    DeepseekV4CompressorKVScoreWithLoRA,
    DeepseekV4GroupedWoAWithLoRA,
    Step5FusedQKVIndexerWithLoRA,
    Step5SparseIndexerWWithLoRA,
    Glm5NextIndexerWkWeightsWithLoRA,
    MLAKVBProjWithLoRA,
    MLAKVBProjWithShardedLoRA,
    MuseSparkQKVOGateWithLoRA,
    MuseSparkQKVOGateWithShardedLoRA,
    VocabParallelEmbeddingWithLoRA,
    ColumnParallelLinearWithLoRA,
    MergedColumnParallelLinearWithLoRA,
    QKVParallelLinearWithLoRA,
    MergedQKVParallelLinearWithLoRA,
    RowParallelLinearWithLoRA,
    ReplicatedLinearWithLoRA,
    LogitsProcessorWithLoRA,
    ColumnParallelLinearWithShardedLoRA,
    QKVParallelLinearWithShardedLoRA,
    MergedColumnParallelLinearWithShardedLoRA,
    MergedColumnParallelLinearVariableSliceWithLoRA,
    MergedQKVParallelLinearWithShardedLoRA,
    RowParallelLinearWithShardedLoRA,
    FusedMoEWithLoRA,
    FusedMoE3DWithLoRA,
)


def is_moe_model(model: nn.Module) -> bool:
    """Checks if the model contains MoERunner layers and warns the user."""
    if any(isinstance(module, MoERunner) for module in model.modules()):
        logger.info_once("MoE model detected. Using fused MoE LoRA implementation.")
        return True
    return False


def from_layer(
    layer: nn.Module,
    max_loras: int,
    lora_config: LoRAConfig,
    packed_modules_list: list,
    model_config: PreTrainedConfig | None = None,
) -> nn.Module:
    for lora_cls in _all_lora_classes:
        # specifying kwargs so they can be easily accessed in decorator
        if lora_cls.can_replace_layer(
            source_layer=layer,
            lora_config=lora_config,
            packed_modules_list=packed_modules_list,
            model_config=model_config,
        ):
            instance_layer = lora_cls(layer)
            instance_layer.create_lora_weights(max_loras, lora_config, model_config)
            return instance_layer
    return layer


def from_layer_logits_processor(
    layer: "LogitsProcessor",
    lm_head: "ParallelLMHead",
    max_loras: int,
    lora_config: LoRAConfig,
    model_config: PreTrainedConfig | None = None,
) -> LogitsProcessorWithLoRA:
    ret = LogitsProcessorWithLoRA(
        layer,
        lm_head.embedding_dim,
        lm_head.weight.dtype,
        lm_head.weight.device,
        lm_head.get_sharded_to_full_mapping(),
    )
    ret.create_lora_weights(max_loras, lora_config, model_config)
    return ret


def from_layer_classification(
    layer: nn.Module,
    max_loras: int,
    lora_config: LoRAConfig,
    model_config: PreTrainedConfig | None = None,
    *,
    is_token_level: bool = False,
) -> BaseClassificationHeadWithLoRA:
    head_cls = (
        TokenClassificationHeadWithLoRA
        if is_token_level
        else ClassificationHeadWithLoRA
    )
    instance_layer = head_cls(layer)
    instance_layer.create_lora_weights(max_loras, lora_config, model_config)
    return instance_layer


def replace_submodule(
    model: nn.Module, module_name: str, new_module: nn.Module
) -> nn.Module:
    """Replace a submodule in a model with a new module."""
    parent = model.get_submodule(".".join(module_name.split(".")[:-1]))
    target_name = module_name.split(".")[-1]
    setattr(parent, target_name, new_module)
    return new_module


def parse_fine_tuned_lora_name(
    name: str, weights_mapper: "WeightsMapper | None" = None
) -> tuple[str, bool]:
    """Parse the name of lora weights.

    Args:
        name: the name of the fine-tuned LoRA, e.g.
            base_model.model.dense1.weight
        weights_mapper: maps the name of weight, e.g.
            `model.` -> `language_model.model.`,
    return:
        tuple(module_name, is_lora_a):
            module_name: the name of the module, e.g. model.dense1,
            is_lora_a whether the tensor is lora_a or lora_b.

    """
    # LoRA weight qualified name usually starts with `base_model.model.`,
    # so we remove the prefix `base_model.model.` to make the following
    # mapping correctly.
    if name.startswith("base_model.model."):
        name = name.replace("base_model.model.", "")
        if weights_mapper:
            mapped_name = weights_mapper._map_name(name)
            if mapped_name is None:
                raise ValueError("Mapped LoRA weight name cannot be None.")
            # recover the prefix `base_model.model.`
            name = "base_model.model." + mapped_name
    else:
        if weights_mapper:
            mapped_name = weights_mapper._map_name(name)
            if mapped_name is None:
                raise ValueError("Mapped LoRA weight name cannot be None.")
            name = mapped_name

    # In some situations, we may not start with `base_model.model.`.
    # If we don't (e.g., ibm-granite/granite-speech-3.3-8b),
    # we should keep the prefix intact.
    start_index = 2 if name.startswith("base_model.model.") else 0

    parts = name.split(".")
    if (parts[-1] == "weight" or parts[-1] == "bias") and len(parts) >= 2:
        if parts[-2] in ["lora_A", "lora_B"] and parts[-1] == "weight":
            new_name = ".".join(parts[start_index:-2])
            return new_name, parts[-2] == "lora_A"
        # For modules_to_save in classification.
        elif parts[-2] in ["score", "classifier"]:
            new_name = parts[-2]
            return new_name, False

    if parts[-1] == "lora_embedding_A" or parts[-1] == "lora_embedding_B":
        new_name = ".".join(parts[start_index:-1])
        return new_name, parts[-1] == "lora_embedding_A"

    raise ValueError(f"{name} is unsupported LoRA weight")


def get_transformers_renames(hf_config: PreTrainedConfig) -> "WeightsMapper | None":
    """Transformers' load-time renames for this model, reversed.

    PEFT saves adapters under the module names Transformers uses at runtime, which
    its `conversion_mapping` may have renamed from the checkpoint's (e.g. GLM-5.3's
    `self_attn.f_a_proj` -> `self_attn.forget_gate.f_a_proj`). As in Transformers'
    `revert_weight_conversion`, the model is created on the meta device so that each
    sub-model's renames are scoped, and they are undone in reverse order. If it
    cannot be created, the unscoped renames of the `model_type` are used instead.
    """
    import torch
    import transformers
    from transformers.conversion_mapping import (
        get_checkpoint_conversion_mapping,
        get_model_conversion_mapping,
    )
    from transformers.core_model_loading import PrefixChange, WeightRenaming
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES

    from vllm.model_executor.models.utils import WeightsMapper

    model_type = hf_config.model_type
    if model_type not in CONFIG_MAPPING_NAMES:
        return None
    transforms = get_checkpoint_conversion_mapping(model_type) or []
    archs = hf_config.architectures or []
    if model_cls := next(
        (c for a in archs if (c := getattr(transformers, a, None))), None
    ):
        config_cls = getattr(transformers, CONFIG_MAPPING_NAMES[model_type])
        try:
            # vLLM may replace the config class with one Transformers can't use
            if type(hf_config) is config_cls:
                config = copy.deepcopy(hf_config)
            else:
                config = config_cls.from_pretrained(hf_config.name_or_path)
            with torch.device("meta"):
                model = model_cls._from_config(config)
            transforms = get_model_conversion_mapping(model, add_legacy=False)
        except Exception as e:
            logger.warning(
                "Failed to create %s to get its checkpoint renamings, using those "
                "of model type %r instead: %s",
                model_cls.__name__,
                model_type,
                e,
            )
    renames = [
        t.reverse_transform()
        for t in reversed(transforms)
        if isinstance(t, WeightRenaming) and not isinstance(t, PrefixChange)
    ]
    return WeightsMapper(orig_to_new_renaming=renames) if renames else None


def is_base_embedding_weights(name: str) -> bool:
    # hardcoded subfixes for input & output embedding weights
    embedding_suffixes = (
        ".embed_tokens.base_layer.weight",
        ".lm_head.base_layer.weight",
    )
    return name.endswith(embedding_suffixes)


def get_supported_lora_modules(model: nn.Module) -> list[str]:
    """In vLLM, all linear layers support LoRA."""
    supported_lora_modules: set[str] = set()
    for name, module in model.named_modules():
        # get the embedding modules if the module's embedding_modules
        # is not empty.
        embedding_modules = getattr(module, "embedding_modules", None)
        if embedding_modules is not None:
            for name in embedding_modules:
                supported_lora_modules.add(name)

        if isinstance(module, (LinearBase, MoERunner)):
            supported_lora_modules.add(name.split(".")[-1])

    return list(supported_lora_modules)


def is_supported_lora_module(
    module_name: str,
    module: nn.Module,
    supported_lora_modules: list[str],
) -> bool:
    """Check if a module is in the model's supported LoRA modules.

    The module name must match a model-supported suffix, and the runtime
    module must belong to a module family handled by LoRA.

    Args:
        module_name: Full dot-separated module name.
        module: Runtime module associated with `module_name`.
        supported_lora_modules: List of module suffixes supported by the
            model.

    Returns:
        True if the module is supported, False otherwise.

    """
    module_suffix = module_name.rsplit(".", 1)[-1]
    if module_suffix not in supported_lora_modules:
        return False

    return isinstance(
        module,
        (
            LinearBase,
            MoERunner,
            VocabParallelEmbedding,
            maybe_get_oot_by_class(VocabParallelEmbedding),
            BaseLayerWithLoRA,
        ),
    )


def is_in_target_modules(
    module_name: str,
    target_modules: list[str] | None,
    packed_modules_mapping: dict[str, list[str]] | None = None,
) -> bool:
    """Check if a module passes the deployment-time target_modules filter.

    When target_modules is None (no restriction), all modules pass.
    Otherwise, the module's suffix must be in the target_modules list.

    Args:
        module_name: Full dot-separated module name.
        target_modules: Optional deployment-time restriction list from
            LoRAConfig.target_modules.
        packed_modules_mapping: Optional model-defined mapping from packed
            runtime module names to their adapter-visible submodule names
            (e.g. `{"gate_up_proj": ["gate_proj", "up_proj"]}`).

    Returns:
        True if the module passes the filter, False otherwise.

    """
    if target_modules is None:
        return True
    target_module_set = set(target_modules)
    module_suffix = module_name.split(".")[-1]
    if module_suffix in target_module_set or module_name in target_module_set:
        return True

    if not packed_modules_mapping:
        return False

    # Runtime packed parent matched by deployment-time child targets.
    packed_children = packed_modules_mapping.get(module_suffix)
    if packed_children and any(child in target_module_set for child in packed_children):
        return True

    # Adapter-visible packed child matched by deployment-time parent target.
    return any(
        module_suffix in children and packed_parent in target_module_set
        for packed_parent, children in packed_modules_mapping.items()
    )


def get_adapter_absolute_path(lora_path: str) -> str:
    """Resolves the given lora_path to an absolute local path.

    If the lora_path is identified as a Hugging Face model identifier,
    it will download the model and return the local snapshot path.
    Otherwise, it treats the lora_path as a local file path and
    converts it to an absolute path.

    Args:
        lora_path (str): The path to the lora model, which can be an absolute
            path, a relative path, or a Hugging Face model identifier.

    Returns:
        str: The resolved absolute local path to the lora model.

    """
    # Check if the path is an absolute path. Return it no matter exists or not.
    if os.path.isabs(lora_path):
        return lora_path

    # If the path starts with ~, expand the user home directory.
    if lora_path.startswith("~"):
        return os.path.expanduser(lora_path)

    # Check if the expanded relative path exists locally.
    if os.path.exists(lora_path):
        return os.path.abspath(lora_path)

    # If the path does not exist locally.
    if envs.VLLM_USE_MODELSCOPE:
        # If using ModelScope, we assume the path is a ModelScope repo.
        from modelscope.hub.snapshot_download import InvalidParameter, snapshot_download
        from requests import HTTPError

        download_fn = lambda: snapshot_download(model_id=lora_path)
        download_exceptions = (HTTPError, InvalidParameter)
        error_log = "Error downloading the ModelScope model"
    else:
        # Otherwise, we assume the path is a Hugging Face Hub repo.
        download_fn = lambda: hf_api().snapshot_download(
            repo_id=lora_path,
        )
        download_exceptions = (HfHubHTTPError, HFValidationError)
        error_log = "Error downloading the HuggingFace model"

    try:
        local_snapshot_path = download_fn()
    except download_exceptions:
        # Handle errors that may occur during the download.
        # Return original path instead of throwing error here.
        logger.exception(error_log)
        return lora_path

    return local_snapshot_path


def process_packed_modules_mapping(
    model: nn.Module,
    force_2d_moe: bool = False,
    enable_moe_shared_loras: bool = False,
) -> dict[str, list[str]]:
    if is_moe_model(model):
        # This method generates and returns a dictionary mapping packed module
        # names to lists of their corresponding submodule names. It includes
        # both static mappings and dynamic mappings for expert layers, where
        # the expert indices are expanded based on the configured number
        # of routed experts.
        packed_modules_mapping = get_packed_modules_mapping(model)
        # The 2D mapping is needed when the model itself is 2D, or when
        # the engine forces the universal 2D wrapper via
        # enable_mixed_moe_lora_format (so 3D models can also load 2D
        # adapters through FusedMoEWithLoRA).
        if enable_moe_shared_loras:
            # Shared MoE adapters store one pre-stacked tensor per
            # expert-projection (experts.w1/w2/w3) rather than a per-expert
            # tensor list, so the packed mapping references the three stack
            # names directly (drives expected_lora_modules and the packing).
            packed_modules_mapping["experts"] = [
                "experts.w1",
                "experts.w2",
                "experts.w3",
            ]
        elif (not model.is_3d_moe_weight) or force_2d_moe:
            # Non-gated MoE yields two entries per expert (no w3); the
            # manager pads them to triplets before packing.
            packed_modules_mapping["experts"] = [
                weight_name.rstrip(".")
                for _, weight_name, _, _ in get_moe_expert_mapping(model)
            ]

        return packed_modules_mapping
    else:
        return get_packed_modules_mapping(model)
