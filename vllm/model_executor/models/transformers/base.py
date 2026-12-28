# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Copyright 2024 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Transformers modeling backend base class."""

from collections.abc import Callable, Iterable
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from functools import cached_property
from itertools import chain
from operator import attrgetter
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NamedTuple

import regex as re
import torch
import transformers
from packaging.version import Version
from torch import nn
from transformers import AutoModel, PreTrainedConfig
from transformers.conversion_mapping import (
    WeightConverter,
    WeightRenaming,
    WeightTransform,
    get_checkpoint_conversion_mapping,
    get_model_conversion_mapping,
)
from transformers.core_model_loading import rename_source_key

from vllm.compilation.decorators import DynamicArgDims, support_torch_compile
from vllm.config.utils import getattr_iter
from vllm.distributed import get_pp_group, get_tp_group
from vllm.distributed.utils import get_pp_indices
from vllm.forward_context import set_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.attention import (
    Attention,
    EncoderOnlyAttention,
    MLAAttention,
)
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.fused_moe import MoERunner, UnquantizedFusedMoEMethod
from vllm.model_executor.layers.linear import (
    LinearBase,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    UnquantizedLinearMethod,
    adjust_block_scale_shard,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)
from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    SupportsEagle,
    SupportsEagle3,
    SupportsLoRA,
    SupportsPP,
    SupportsQuant,
)
from vllm.model_executor.models.interfaces_base import VllmModel
from vllm.model_executor.models.transformers.fuser import BaseFuser, Fusers
from vllm.model_executor.models.transformers.fusers import (
    AttentionFuser,
    KVCompressor,
    MLAFuser,
)
from vllm.model_executor.models.transformers.fusers.attention import (
    VLLM_ATTN_ATTR,
    VLLM_ATTN_IMPL,
)
from vllm.model_executor.models.transformers.utils import (
    attrsetter,
    can_enable_torch_compile,
    decoder_mutates_inputs_embeds,
    get_feature_request_tip,
    get_tp_style,
    has_bidirectional_attention,
    infer_dynamic_arg_dims,
    init_on_device_without_buffers,
    log_replacement,
    maybe_disable_dynamic_rope_update,
    named_state,
    replace_conv_class,
    replace_embedding_class,
    replace_layernorm_class,
    replace_linear_class,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    ShardId,
    ShardIds,
    WeightsMapper,
    WeightsTransformFn,
    is_pp_missing_parameter,
    make_empty_intermediate_tensors_factory,
    maybe_prefix,
    spec_decode_needs_target_embed,
)
from vllm.model_executor.offloader import BaseOffloader, NoopOffloader, get_offloader
from vllm.model_executor.parameter import (
    BlockQuantScaleParameter,
    PerTensorScaleParameter,
)
from vllm.models.deepseek_v4.attention import CompressedAttention
from vllm.models.deepseek_v4.common.grouped_wo_a import DeepseekV4GroupedWoA
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors

if TYPE_CHECKING:
    from transformers import PreTrainedModel

    from vllm.config import VllmConfig

logger = init_logger(__name__)

UNQUANTIZED_METHODS = (
    type(None),
    UnquantizedLinearMethod,
    UnquantizedEmbeddingMethod,
    UnquantizedFusedMoEMethod,
)

NESTED_ATTN_SCALE_MAPPER = WeightsMapper(
    orig_to_new_regex={
        re.compile(
            rf"(?<!\.{VLLM_ATTN_ATTR})\.{VLLM_ATTN_ATTR}"
            r"\.([qkv]_(?:scale|zero_point))$"
        ): rf".{VLLM_ATTN_ATTR}.{VLLM_ATTN_ATTR}.\1",
    }
)
"""For Transformers attention modules named `VLLM_ATTN_ATTR` (e.g. GPT-J). Their
checkpoint KV-cache scales belong to the nested vLLM `Attention`, but the cache scale
mapper skips them because they already end in `.attn.k_scale`."""

FULL_ATTENTION_UP_TO = {
    "chunked_attention": "attention_chunk_size",
    "indexed_attention": "index_topk",
}
"""Layer type -> config field with the length up to which it equals full attention."""


class PPMissingScalar(PPMissingLayer):
    """A `PPMissingLayer` that returns a scalar zero instead of its input.

    For layers whose input is not hidden states (e.g. learned position embeddings),
    where passing the input through would give the wrong shape."""

    def __init__(self):
        super().__init__()
        self.register_buffer("zero", torch.zeros(()), persistent=False)

    def forward(self, *args, **kwargs) -> torch.Tensor:
        return self.zero


class PreTrainedModelClasses(NamedTuple):
    decoder: type["PreTrainedModel"]
    encoders: dict[str, type["PreTrainedModel"]]
    """Modality -> encoder class, for each modality that has one."""


class Base(
    nn.Module,
    VllmModel,
    SupportsQuant,
    SupportsLoRA,
    SupportsPP,
    SupportsEagle,
    SupportsEagle3,
    EagleModelMixin,
):
    hf_to_vllm_mapper: WeightsMapper
    supports_aux_hidden_states_over_pp = True
    _tower_model_names: tuple[str, ...] = ()
    """Read by `recursive_replace`, so text-only models need this empty default."""

    def __init__(self, *, vllm_config: "VllmConfig", prefix: str = ""):
        nn.Module.__init__(self)
        logger.info("Using Transformers modeling backend.")

        self.vllm_config = vllm_config
        self.config = vllm_config.model_config.hf_config
        self.text_config = self.config.get_text_config()
        self.cache_config = vllm_config.cache_config
        self.compilation_config = vllm_config.compilation_config
        self.device_config = vllm_config.device_config
        self.model_config = vllm_config.model_config
        self.parallel_config = vllm_config.parallel_config
        self.quant_config = vllm_config.quant_config

        self.pp_group = get_pp_group()
        self.tp_group = get_tp_group()

        # Attrs for weight loading (see self.load_weights)
        self.ignore_unexpected_prefixes: list[str] = []
        """Ignore unexpected weights whose qualname starts with these prefixes."""
        self.ignore_unexpected_suffixes: list[str] = []
        """Ignore unexpected weights whose qualname ends with these suffixes."""
        self.packed_modules_mapping: dict[str, list[str]] = {}
        """Fused module -> constituent projections, populated by `recursive_replace`
        for the quantization machinery and loaders (e.g. bitsandbytes)."""
        self.fusers: dict[str, list[BaseFuser]] = {}
        """Module qualname -> the fusers applied to it, populated
        by `recursive_replace` for `_create_attention_instances`."""
        self.attention_fusers: dict[int, tuple[str, AttentionFuser]] = {}
        """`layer_idx` -> the qualname and fuser of the module computing that
        layer's attention, populated by `recursive_replace` for
        `_create_attention_instances`."""

        # Attrs for Eagle3 (see self.set_aux_hidden_state_layers)
        self._layer_names: dict[int, str] = {}
        """Mapping from layer index to layer name for Eagle3."""
        self._aux_hidden_states: list[torch.Tensor] = []
        """Eagle3 aux hidden states recorded by hooks during the forward pass."""

        self._pre_decoder_layer_replace: Callable[[nn.Module, str], None]
        """Called on each decoder layer before `recursive_replace` replaces it."""
        self._pre_decoder_layer_replace = lambda layer, prefix: None

        if self.quant_config:
            quant_method_name = self.quant_config.get_name()
            # Check for unsupported quantization methods.
            if quant_method_name in ("mxfp4", "gpt_oss_mxfp4"):
                raise NotImplementedError(
                    "Transformers modeling backend does "
                    "not support MXFP4 quantization yet."
                )

        if self.model_config.uses_mrope:
            # CUDA graphs replay their capture-time input addresses, see `forward`
            max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
            num_dims = self.model_config.mrope_num_dims
            mrope_positions = torch.zeros(num_dims * max_tokens, dtype=torch.long)
            self.register_buffer("mrope_positions", mrope_positions, persistent=False)

        self._patch_config()
        self._decorate_for_torch_compile()
        # Init on "meta" to delay allocating GPU tensors
        with (
            self._mark_model_components(vllm_config),
            init_on_device_without_buffers("meta"),
        ):
            self.model: PreTrainedModel = self._create_model()

        # Before the pipeline parallel split, which may remove their parent modules
        self._input_embeddings = set(self.model.get_input_embeddings().modules())
        # LoRA matches embeddings by the last part of their name, which varies by model
        vocab_embeddings = self._vocab_embeddings()
        embedding_modules = {
            name.rpartition(".")[2]: "input_embeddings"
            for name, module in self.model.named_modules()
            if module in vocab_embeddings
        }
        self.embedding_modules = self.embedding_modules | embedding_modules

        # Create weight name to module qualname mapper
        self._create_hf_to_vllm_mapper()
        # Apply mapping to quantization config if needed
        self._maybe_apply_model_mapping()
        # Remove layers not on this pipeline parallel rank
        self.start_layer, self.end_layer = self._pp_indices()
        self.pipeline_parallel()
        # Skip the device sync of rope updates where `inv_freq` can be fixed
        maybe_disable_dynamic_rope_update(self.model.get_decoder(), vllm_config)
        # Substitute remaining layers with vLLM's layers as needed
        self.replace_modules()
        # Create attention instances for KV cache allocation
        self._create_attention_instances(prefix)

        # Initialize any parameters that have not had their modules replaced
        self.init_parameters(self.model)

        # Upcast weights Transformers always keeps in fp32
        self.keep_in_fp32(self.model)

        # Later pipeline ranks pass their received hidden states to the first layer
        self._intermediate_hidden_states: torch.Tensor | None = None
        self._copy_intermediate_hidden_states = False
        if not self.pp_group.is_first_rank and (layers := self._decoder_layers):
            hidden_size = self.text_config.hidden_size
            # Run eagerly, compiling here would trace the probe
            with set_forward_context(None, vllm_config, skip_compiled=True):
                mutates = decoder_mutates_inputs_embeds(
                    self.model,
                    layers[self.start_layer],
                    hidden_size,
                    self.model_config.mrope_num_dims,
                )
            if mutates:
                max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
                # Piecewise CUDA graphs require a stable address for the saved input
                self.register_buffer(
                    "_intermediate_hidden_states_buffer",
                    torch.zeros(1, max_tokens, hidden_size),
                    persistent=False,
                )
                self._copy_intermediate_hidden_states = True
            layers[self.start_layer].register_forward_pre_hook(
                self._inject_intermediate_hidden_states, with_kwargs=True
            )

        # Pipeline parallel intermediate tensors
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states"], self.text_config.hidden_size
        )

    def _patch_config(self):
        """Patch the config to ensure that the model is created correctly:

        - Sets the attention implementation to "vllm" so the attention instances from
        `_create_attention_instances` are used
        - Sets the dtype to the default torch dtype set by vLLM because Transformers
        uses the config dtype when creating the model
        - Sets `tie_word_embeddings` on both configs, the top-level value wins
        """
        self.text_config._attn_implementation = VLLM_ATTN_IMPL
        self.config.dtype = torch.get_default_dtype()
        if not hasattr(self.config, "tie_word_embeddings"):
            self.config.tie_word_embeddings = getattr(
                self.text_config, "tie_word_embeddings", False
            )
        self.text_config.tie_word_embeddings = self.config.tie_word_embeddings

    @contextmanager
    def _mark_model_components(self, vllm_config: "VllmConfig"):
        """Mark language model and tower submodules as `self.model` is created.

        Nothing to do in `Base`, `MultiModalMixin` will override."""
        yield

    @cached_property
    def _from_config_kwargs(self) -> dict[str, Any]:
        """The kwargs used to create `self.model`."""
        return dict(
            config=self.config,
            dtype=self.model_config.dtype,
            trust_remote_code=self.model_config.trust_remote_code,
        )

    def _create_model(self) -> "PreTrainedModel":
        """Create the Transformers model that `self.model` wraps."""
        return AutoModel.from_config(**self._from_config_kwargs)

    def _find_encoder_classes(
        self, model: "PreTrainedModel"
    ) -> dict[str, type["PreTrainedModel"]]:
        """Find the encoder class of each modality `model` has one for.

        Text models have none. Multi-modal ones override this.
        """
        return {}

    @cached_property
    def _pre_trained_model_classes(self) -> PreTrainedModelClasses:
        """The decoder class and the encoder class of each modality that has one.

        Both come from a single throwaway model, since building one is not cheap.
        """
        with torch.device("meta"):
            model: PreTrainedModel = AutoModel.from_config(**self._from_config_kwargs)
        model_classes = PreTrainedModelClasses(
            decoder=type(model.get_decoder()),
            encoders=self._find_encoder_classes(model),
        )
        del model

        logger.debug("Identified model classes as: %s", model_classes)
        return model_classes

    def _decorate_cls_for_torch_compile(
        self,
        cls: type["PreTrainedModel"],
        dynamic_arg_dims: DynamicArgDims | None,
        enable_if: Callable[["VllmConfig"], bool],
        is_encoder: bool,
    ):
        """Decorate `cls` to indicate to vLLM that it supports torch compile.

        Args:
            cls: The PreTrainedModel class to decorate.
            dynamic_arg_dims: A mapping from argument name to the dynamic dimensions
                of the argument. If None, default dynamic arg dims will be used. See
                [`support_torch_compile`][vllm.compilation.decorators.support_torch_compile]
                for more details.
            enable_if: A function which takes in the vLLM config and returns whether
                torch compile should be enabled for this class.
            is_encoder: Whether the class being decorated is an encoder.

        """
        logger.debug(
            "Decorating `%s` as %s for torch compile with dynamic_arg_dims of %s",
            cls.__name__,
            "encoder" if is_encoder else "decoder",
            dynamic_arg_dims,
        )

        support_torch_compile(
            dynamic_arg_dims=dynamic_arg_dims,
            enable_if=enable_if,
            is_encoder=is_encoder,
            use_aot_compile=False,
        )(cls)

    def _decorate_for_torch_compile(self):
        """Decorate the model's decoder class to indicate to vLLM that it
        supports torch compile if `can_enable_torch_compile` is True."""
        decoder_cls = self._pre_trained_model_classes.decoder
        # Applied to a PreTrainedModel so every input has a batch dimension
        dynamic_arg_dims = infer_dynamic_arg_dims(decoder_cls, dim=1)
        dynamic_arg_dims.pop("attention_mask", None)
        dynamic_arg_dims.update(
            input_ids=1,  # shape: [1, seq_len]
            inputs_embeds=1,  # shape: [1, seq_len, hidden_size]
            position_ids=-1,  # shape: [1, seq_len] or [dims, 1, seq_len] for mrope
        )
        self._decorate_cls_for_torch_compile(
            cls=decoder_cls,
            dynamic_arg_dims=dynamic_arg_dims,
            enable_if=can_enable_torch_compile,
            is_encoder=False,
        )

    def _create_hf_to_vllm_mapper(self):
        """Create a WeightsMapper to map checkpoint weight names to module qualnames.

        This handles:

        - Transformers weight renaming from `WeightRenaming`
        - Checkpoints saved with a base model prefix that is not `model`
        - Checkpoints saved with no base model prefix
        """
        orig_to_new_renaming: list[WeightRenaming] = []
        orig_to_new_regex: dict[re.Pattern, str | None] = {}
        self.weight_converters: list[WeightConverter] = []

        for mapping in self._weight_conversions():
            # Handle weights which have been renamed in Transformers
            if isinstance(mapping, WeightRenaming):
                orig_to_new_renaming.append(mapping)
            # Handle weights which Transformers splits or concatenates, except into
            # or from a number of tensors read from the config
            # TODO: Use `isinstance` once the minimum Transformers version is >= 5.20
            elif isinstance(mapping, WeightConverter) and all(
                type(op).__name__ in ("Chunk", "Split", "Concatenate")
                and getattr(op, "num_shards_attribute", None) is None
                for op in mapping.operations
            ):
                self.weight_converters.append(mapping)

        # Standardise base model prefix
        bmp = self.model.base_model_prefix
        expected_bmp = r"model.\1"
        # Handle checkpoints saved with different base model prefix
        if bmp and bmp != "model":
            different_bmp_pattern = re.compile(rf"^{bmp}\.(.+)")
            orig_to_new_regex[different_bmp_pattern] = expected_bmp
        # Handle direct children of self.model which were saved without the model prefix
        direct_children = chain(
            self.model.named_children(),
            self.model.named_parameters(recurse=False),
            self.model.named_buffers(recurse=False),
        )
        model_children = "|".join(name for name, _ in direct_children)
        missing_bmp_pattern = re.compile(rf"^(?!model\.)(({model_children}).*)")
        orig_to_new_regex[missing_bmp_pattern] = expected_bmp
        # Handle weights saved as direct children of self.model which no longer are
        unexpected_bmp_pattern = re.compile(rf"^(model\.)((?!{model_children}).+)")
        orig_to_new_regex[unexpected_bmp_pattern] = r"\2"
        # Handle lm_head which was saved inside the base model
        nested_lm_head_pattern = re.compile(r"^model\.(.+\.)?(lm_head.+)")
        orig_to_new_regex[nested_lm_head_pattern] = r"\2"

        # Before the other transforms, which expect Transformers' names
        weights_transforms: list[WeightsTransformFn] = [self._apply_conversion_mapping]
        if self.model._keys_to_ignore_on_load_unexpected:
            weights_transforms.append(self._drop_ignored_unexpected)

        self.hf_to_vllm_mapper = WeightsMapper(
            weights_transforms=weights_transforms,
            orig_to_new_renaming=orig_to_new_renaming,
            orig_to_new_regex=orig_to_new_regex,
        )

    def _weight_conversions(self) -> list[WeightTransform]:
        """The Transformers weight conversions that apply to `self.model`."""
        mappings = get_model_conversion_mapping(self.model)
        # Ensure layers that are part of the model, but not AutoModel, get their mapping
        instantiated = {type(m).__name__ for m in self.model.modules()}
        for arch in self.config.architectures or []:
            if arch not in instantiated:
                mappings.extend(get_checkpoint_conversion_mapping(arch) or [])
        return mappings

    def _tp_plan(self) -> dict:
        """The tensor parallel plan of `self.model`, relative to `self.model`."""
        return self.model.tp_plan or {}

    def pipeline_parallel(self):
        """Apply the model's pipeline parallelization plan."""
        if self.pp_group.world_size <= 1:
            return

        module, names = self._pp_split
        if not self.model.supports_pp_plan:
            tip = get_feature_request_tip(
                self.model_config.model, self.model_config.trust_remote_code
            )
            logger.warning_once(
                "%s does not define a pipeline parallel plan. The Transformers "
                "modeling backend will infer the split from the layers of %s in order "
                "of declaration and keep parameter-free modules on every rank. This "
                "may fail if the model's structure is non-standard. %s",
                type(self.model).__name__,
                type(module).__name__,
                tip,
            )

        if (layers := self._decoder_layers) is None:
            raise ValueError(f"Could not identify the decoder layers of {type(module)}")
        # attrgetter in case the module is nested (e.g. "text_model.layers")
        module_list_idx = next(
            i for i, name in enumerate(names) if attrgetter(name)(module) is layers
        )

        # Layers before module list
        keep_input_embeddings = (
            self.config.tie_word_embeddings and self.pp_group.is_last_rank
        ) or spec_decode_needs_target_embed(self.vllm_config)
        for name in names[:module_list_idx]:
            if self.pp_group.is_first_rank:
                break
            child = attrgetter(name)(module)
            is_input_embedding = not self._input_embeddings.isdisjoint(child.modules())
            if is_input_embedding and keep_input_embeddings:
                continue
            missing = (
                PPMissingScalar()
                if isinstance(child, nn.Embedding) and not is_input_embedding
                else PPMissingLayer()
            )
            # attrsetter in case the module is nested (e.g. "text_model.embed_tokens")
            attrsetter(name)(module, missing)

        # Module list
        start_layer, end_layer = self._pp_indices()
        for i in range(len(layers)):
            if start_layer <= i and i < end_layer:
                continue
            layers[i] = PPMissingLayer()

        # Layers after module list
        for name in names[module_list_idx + 1 :]:
            # Modules that should be on last rank
            if not self.pp_group.is_last_rank:
                # attrsetter in case the module is nested (e.g. "text_model.norm")
                attrsetter(name)(module, PPMissingLayer())

    @cached_property
    def _pp_split(self) -> tuple[nn.Module, list[str]]:
        """The module the pipeline parallel split is applied to, and the names (in
        order) of its children that the split assigns to ranks."""
        if self.model.supports_pp_plan:
            return self.model, list(self.model._pp_plan.keys())
        module = self.model.get_decoder()
        has_parameters = lambda m: next(m.parameters(), None) is not None
        return module, [n for n, c in module.named_children() if has_parameters(c)]

    @cached_property
    def _decoder_layers(self) -> nn.ModuleList | None:
        """The decoder layers, i.e. the only `ModuleList` in `self._pp_split`, if it
        has `num_hidden_layers` entries."""
        module, names = self._pp_split

        def get(name: str) -> nn.Module | None:
            # A plan may name a module the model lacks (e.g. `MtpModel`'s "norm")
            try:
                return attrgetter(name)(module)
            except AttributeError:
                return None

        module_lists = [m for n in names if isinstance(m := get(n), nn.ModuleList)]
        if len(module_lists) != 1:
            return None
        # Some models have multiple attention layers per entry
        layers = module_lists[0]
        return layers if len(layers) == self.text_config.num_hidden_layers else None

    def _inject_intermediate_hidden_states(self, module, args, kwargs):
        """Pass the hidden states from the previous pipeline rank to `module` unchanged.

        The decoder still runs its pre-layer code for masks and rotary embeddings, but
        anything it does to the hidden states was already done on the first rank."""
        if (hidden_states := self._intermediate_hidden_states) is None:
            return None
        if self._copy_intermediate_hidden_states:
            # Sliced here so the token count stays dynamic under torch.compile
            buffer = self._intermediate_hidden_states_buffer
            hidden_states = buffer[:, : hidden_states.shape[1]]
        if args:
            return (hidden_states, *args[1:]), kwargs
        return args, kwargs | {"hidden_states": hidden_states}

    def _offloader(self) -> BaseOffloader:
        """The offloader for the decoder layers."""
        return get_offloader()

    def _vocab_embeddings(self) -> set[nn.Embedding]:
        """The `nn.Embedding`s in `self.model` which hold a vocab table."""

        def vocab_sizes(config: PreTrainedConfig):
            for key, value in vars(config).items():
                if isinstance(value, PreTrainedConfig):
                    yield from vocab_sizes(value)
                elif "vocab_size" in key and isinstance(value, int):
                    yield value

        sizes = set(vocab_sizes(self.config))
        # `get_input_embeddings` may return a module which composes the `nn.Embedding`
        embeddings = {m for m in self._input_embeddings if isinstance(m, nn.Embedding)}
        embeddings.update(
            module
            for module in self.model.modules()
            if isinstance(module, nn.Embedding) and module.num_embeddings in sizes
        )
        return embeddings

    def replace_modules(self):
        """Replace modules in `self.model` as needed (see `recursive_replace`)."""
        self.recursive_replace(self.model, prefix="model")

    def recursive_replace(self, root: nn.Module, prefix: str):
        """Recursively replace modules in `root`, at `prefix`, as needed.

        Currently, this replaces:

        - GLUs with a fused `MergedColumnParallelLinear` + `...AndMul`
        - Attention QKV projections with a fused `QKVParallelLinear` + split
        - `nn.Linear` with vLLM's tensor parallel linear classes, except modules
          with a custom forward, which are retained
        - `nn.Conv2d` / `nn.Conv3d` with vLLM's `Conv2d` / `Conv3d`
        - Vocab `nn.Embedding`s with vLLM's `VocabParallelEmbedding`
        - RMSNorm (detected from their dataflow) with vLLM's `RMSNorm`or `GemmaRMSNorm`
        - `nn.LayerNorm` with vLLM's `LayerNorm`
        - KV compressors with a `KVCompressor` on vLLM's compressor and cache
        """
        tp_plan = self._tp_plan()

        if not tp_plan and self.tp_group.world_size > 1:
            tip = get_feature_request_tip(
                self.model_config.model, self.model_config.trust_remote_code
            )
            logger.warning_once(
                "%s does not define a tensor parallel plan. The Transformers modeling "
                "backend will shard the model the best it can during graph fusion and "
                "replicate the rest. This may be suboptimal or fail if the model does "
                "not fuse cleanly. %s",
                type(self.model).__name__,
                tip,
            )

        # Prefix the patterns because we always start from `self.model`
        tp_plan = {maybe_prefix("model", k): v for k, v in tp_plan.items()}
        vocab_embeddings = self._vocab_embeddings()

        orig_to_new_stacked: dict[str, tuple[str, ShardId]] = {}

        def register_fusion(fuser: BaseFuser, prefix: str, module: nn.Module):
            """Register a fused layer's mappings just before it is built."""
            self.fusers.setdefault(prefix, []).append(fuser)

            if (
                isinstance(fuser, AttentionFuser)
                and (index := fuser.layer_index(module, prefix)) is not None
            ):
                if index in self.attention_fusers:
                    other, _ = self.attention_fusers[index]
                    raise ValueError(
                        f"Layer {index} dispatches attention from more than one "
                        f"module ({other} and {prefix}), which one vLLM attention "
                        "layer cannot serve."
                    )
                self.attention_fusers[index] = (prefix, fuser)
                arch_config = self.model_config.model_arch_config
                layer_types = getattr(self.text_config, "layer_types", None)
                layers_differ = arch_config.per_layer_overrides or layer_types
                if layers_differ and not hasattr(module, "layer_idx"):
                    logger.warning_once(
                        "%s does not declare `layer_idx`, so the layer each one "
                        "is configured as is inferred from its name.",
                        type(module).__name__,
                    )

            orig_to_new_stacked.update(fuser.orig_to_new_stacked(prefix))

            packed_modules_mapping = fuser.packed_modules_mapping
            self.packed_modules_mapping.update(packed_modules_mapping)
            if self.quant_config is not None:
                self.quant_config.packed_modules_mapping.update(packed_modules_mapping)

        offloader = self._offloader()
        if (decoder_layers := self._decoder_layers) is None and not isinstance(
            offloader, NoopOffloader
        ):
            logger.warning_once(
                "Could not identify the decoder layers of %s, so weight offloading "
                "will not be applied to them.",
                type(self.model).__name__,
            )
        # Decoder layers are detected as they are built, after their pre-replace hook
        fusers = Fusers(root, self.vllm_config, skip=decoder_layers)

        def _materialise(module: nn.Module, prefix: str) -> nn.Module:
            """Initialise `module` as `__init__` would, so it can be offloaded early."""
            self.init_parameters(module)
            self.keep_in_fp32(module, prefix.removeprefix("model."))
            return module

        def _replace_decoder_layers(layers: nn.ModuleList, prefix: str):
            """Replace this rank's decoder layers, offloading each as it is built."""
            # Record the layers for Eagle3
            for name, _ in layers.named_children():
                self._layer_names[int(name)] = f"{prefix}.{name}".removeprefix("model.")
            # MTP weights should not be loaded into the base model
            num_layers = self.text_config.num_hidden_layers
            names = (
                "n_predict",  # Override from SpeculativeConfig
                "num_nextn_predict_layers",  # Most models
                "mtp_num_hidden_layers",  # Qwen 3.5
            )
            n_predict = getattr_iter(self.text_config, names, 0) or 0
            self.ignore_unexpected_prefixes.extend(
                f"{prefix}.{i}." for i in range(num_layers, num_layers + n_predict)
            )

            def build_layers():
                for i in range(*self._pp_indices()):
                    layer_prefix = f"{prefix}.{i}"
                    self._pre_decoder_layer_replace(layers[i], layer_prefix)
                    fusers.add(layers[i])
                    _replace_child(layers, str(i), layers[i], prefix)
                    yield _materialise(layers[i], layer_prefix)

            offloader.wrap_modules(build_layers())

        def _replace_tower(tower: nn.Module, prefix: str):
            """Replace a tower, offloading it whole once it is built."""
            for child_name, child_module in tower.named_children():
                _replace_child(tower, child_name, child_module, prefix)
            if offloader.supports_tower_offload:
                towers = (_materialise(t, prefix) for t in [tower])
                offloader.wrap_modules(towers, prefix=prefix)

        def _recursive_replace(module: nn.Module, prefix: str):
            if module is decoder_layers:
                _replace_decoder_layers(module, prefix)
                return
            if prefix in self._tower_model_names:
                _replace_tower(module, prefix)
                return
            for child_name, child_module in module.named_children():
                _replace_child(module, child_name, child_module, prefix)

        def _replace_child(
            module: nn.Module, child_name: str, child_module: nn.Module, prefix: str
        ):
            new_module = child_module
            qual_name = maybe_prefix(prefix, child_name)
            # Replace modules as needed
            if isinstance(child_module, nn.Linear):
                style = get_tp_style(tp_plan, qual_name)
                is_sharded = style == "colwise" and self.tp_group.world_size > 1
                if (
                    hasattr(child_module, "n_groups")
                    and not list(child_module.children())
                    and style in ("colwise", "replicate")
                    and (is_sharded or self.quant_config is not None)
                ):
                    # One projection per head group, e.g. DeepSeek-V4's `o_a_proj`.
                    # Transformers' own is faster, but can't be quantized or sharded.
                    new_module = DeepseekV4GroupedWoA(
                        child_module.in_features,
                        child_module.out_features,
                        n_groups=child_module.n_groups,
                        bias=child_module.bias is not None,
                        quant_config=self.quant_config,
                        prefix=qual_name,
                        return_bias=False,
                        disable_tp=style == "replicate",
                    )
                else:
                    new_module = replace_linear_class(
                        child_module, style, self.quant_config, prefix=qual_name
                    )
                if new_module is child_module:
                    _recursive_replace(child_module, prefix=qual_name)
            elif isinstance(child_module, (nn.Conv2d, nn.Conv3d)):
                new_module = replace_conv_class(child_module)
            elif child_module in vocab_embeddings:
                new_module = replace_embedding_class(
                    child_module, self.quant_config, prefix=qual_name
                )
            elif isinstance(child_module, nn.LayerNorm):
                new_module = replace_layernorm_class(child_module)
            elif child_module_fusers := fusers[child_module]:
                for fuser in child_module_fusers:
                    register_fusion(fuser, qual_name, child_module)
                    new_module = fuser.fuse(
                        new_module, qual_name, self.vllm_config, tp_plan=tp_plan
                    )
                    logger.info_once(fuser.info(child_name))
                _recursive_replace(new_module, prefix=qual_name)
            elif not isinstance(child_module, MoERunner):
                # MoERunner can contain aliases of shared experts and gates,
                # so we don't want to recurse into it and break weight loading.
                _recursive_replace(child_module, prefix=qual_name)

            if new_module is not child_module:
                setattr(module, child_name, new_module)
                log_replacement(qual_name, child_module, new_module)

        _recursive_replace(root, prefix=prefix)

        self.hf_to_vllm_mapper |= WeightsMapper(orig_to_new_stacked=orig_to_new_stacked)

    def _pp_indices(self) -> tuple[int, int]:
        """The range of decoder layers on this pipeline parallel rank."""
        return get_pp_indices(
            self.text_config.num_hidden_layers,
            self.pp_group.rank_in_group,
            self.pp_group.world_size,
        )

    def _create_attention_instances(self, prefix: str = ""):
        """Create `Attention` instances to inform KV cache allocation."""
        text_config = self.text_config
        model_arch_config = self.model_config.model_arch_config
        attn_classes = {i: self._get_attn_cls(i) for i in range(*self._pp_indices())}
        # `[i]` is the whole-model config unless the checkpoint is heterogeneous, in
        # which case it is this layer's own geometry.
        arch_configs = {i: model_arch_config[i] for i in attn_classes}

        # Full attention gets the latent of an MLA layer expanded for every head
        expanded_head_sizes = {}
        for i, attn_cls in attn_classes.items():
            attn_module = self.get_submodule(self.attention_fusers[i][0])
            is_mla = getattr(attn_module, "kv_lora_rank", None) is not None
            if is_mla and issubclass(attn_cls, Attention):
                expanded_head_sizes[i] = (
                    attn_module.qk_nope_head_dim + attn_module.qk_rope_head_dim
                )
        full_layers = [i for i, c in attn_classes.items() if issubclass(c, Attention)]
        if (
            full_layers
            and self.model_config.use_mla
            and self.parallel_config.decode_context_parallel_size > 1
        ):
            raise ValueError(
                "Decode context parallelism needs every layer of an MLA model to keep "
                f"a latent KV cache, but layers {full_layers} use full attention."
            )
        if len(full_layers) == len(attn_classes):
            if expanded_head_sizes:
                model_arch_config.head_size = max(expanded_head_sizes.values())
            # Layers which aren't MLA by config say nothing about other pipeline ranks
            if any(arch_configs[i].is_deepseek_mla for i in full_layers):
                model_arch_config.is_deepseek_mla = False

        logits_soft_cap = getattr(text_config, "attn_logit_softcapping", None)
        layer_types = getattr(text_config, "layer_types", None)
        if (
            full_layers
            and self.model_config.use_mla
            and self.vllm_config.kv_transfer_config is not None
        ):
            raise ValueError(
                "KV connectors aren't supported for an MLA model whose layers "
                f"{full_layers} use full attention."
            )

        for i, attn_cls in attn_classes.items():
            attn_prefix, attn_fuser = self.attention_fusers[i]
            attn_module = self.get_submodule(attn_prefix)

            layer_type = layer_types[i] if layer_types else None
            # Any other type would silently run as full attention
            if not issubclass(attn_cls, CompressedAttention) and layer_type not in (
                None,
                "full_attention",
                "sliding_attention",
            ):
                field = FULL_ATTENTION_UP_TO.get(layer_type)
                max_len = getattr(text_config, field, 0) if field else 0
                if self.model_config.max_model_len > max_len:
                    hint = (
                        f" It is the same as full attention up to {max_len} tokens, "
                        f"so `--max-model-len {max_len}` avoids this error."
                        if max_len
                        else ""
                    )
                    raise ValueError(
                        f"Layer {i} uses `{layer_type}`, which the Transformers "
                        f"modeling backend does not support.{hint}"
                    )
                logger.warning_once(
                    "The Transformers modeling backend runs `%s` layers as full "
                    "attention, which is the same up to %d tokens. `--max-model-len` "
                    "can't be higher than that for this model.",
                    layer_type,
                    max_len,
                )

            arch_config = arch_configs[i]
            if i in expanded_head_sizes:
                arch_config = replace(
                    arch_config,
                    is_deepseek_mla=False,
                    head_size=expanded_head_sizes[i],
                    total_num_kv_heads=arch_config.total_num_attention_heads,
                )
            num_heads = self.model_config.get_num_attention_heads(
                self.parallel_config, arch_config
            )
            head_size = arch_config.head_size
            if (scale := attn_fuser.scale(attn_module)) is None:
                # Default to Llama scale if AttentionFuser couldn't identify it
                scale = head_size**-0.5
            sliding_window = None
            if layer_type == "sliding_attention":
                sliding_window = text_config.sliding_window

            kwargs = dict(
                num_heads=num_heads,
                scale=scale,
                cache_config=self.cache_config,
                quant_config=self.quant_config,
                prefix=maybe_prefix(prefix, f"{attn_prefix}.{VLLM_ATTN_ATTR}"),
            )

            if issubclass(attn_cls, CompressedAttention):
                if self.quant_config is not None:
                    # It lists the indexer under its Transformers names
                    new, renames = f"{kwargs['prefix']}.", {}
                    for name, child in attn_module.named_children():
                        if isinstance(child, KVCompressor):
                            old = maybe_prefix(prefix, f"{attn_prefix}.{name}.")
                            renames[f"{old}indexer.q_b_proj"] = f"{new}indexer.wq_b"
                            renames[old] = new
                    self.quant_config.apply_vllm_mapper(
                        WeightsMapper(orig_to_new_prefix=renames)
                    )
                # Reads the rest from the config, like native DeepSeek-V4
                kwargs = dict(
                    vllm_config=self.vllm_config,
                    prefix=kwargs["prefix"],
                    scale=scale,
                    topk_indices_buffer=self._topk_indices_buffer,
                )
            elif attn_cls is MLAAttention:
                mla_fuser = next(
                    f for f in self.fusers[attn_prefix] if isinstance(f, MLAFuser)
                )
                kwargs.update(
                    qk_nope_head_dim=attn_module.qk_nope_head_dim,
                    qk_rope_head_dim=attn_module.qk_rope_head_dim,
                    v_head_dim=attn_module.v_head_dim,
                    q_lora_rank=getattr(attn_module, "q_lora_rank", None),
                    kv_lora_rank=attn_module.kv_lora_rank,
                    kv_b_proj=attn_module.get_submodule(mla_fuser.kv_b_proj_name),
                    sliding_window=sliding_window,
                )
            else:
                kwargs.update(
                    head_size=head_size,
                    num_kv_heads=self.model_config.get_num_kv_heads(
                        self.parallel_config, arch_config
                    ),
                    logits_soft_cap=logits_soft_cap,
                    per_layer_sliding_window=sliding_window,
                )

                for proj in attn_module.children():
                    if (
                        isinstance(proj, QKVParallelLinear)
                        and not proj.disable_tp
                        and proj.tp_size != self.tp_group.world_size
                    ):
                        kwargs.update(
                            num_heads=proj.num_heads,
                            num_kv_heads=proj.num_kv_heads,
                            num_output_heads=num_heads,
                        )

                # Handle attention sinks
                if (sinks := attn_fuser.sinks(attn_module)) is not None:
                    kwargs["sinks"] = sinks

            attn_instance = attn_cls(**kwargs)
            if isinstance(attn_instance, CompressedAttention):
                self._bind_compressed_attention(attn_module, attn_fuser, attn_instance)

            # Attach the instance to the module it serves, which is the only way it
            # is in the module tree at all: a plain dict is invisible to
            # `nn.Module.__setattr__`. Being in the tree runs its
            # `process_weights_after_loading` and moves its KV-scale buffers with
            # `model.to(device)`, and lets the attention interface read it off the
            # module rather than index by `module.layer_idx`, an `int` that bakes
            # layer identity into the traced graph and so costs one compiled
            # artifact per layer.
            setattr(attn_module, VLLM_ATTN_ATTR, attn_instance)

        attn_prefixes = (prefix for prefix, _ in self.attention_fusers.values())
        if any(p.endswith(f".{VLLM_ATTN_ATTR}") for p in attn_prefixes):
            self.hf_to_vllm_mapper |= NESTED_ATTN_SCALE_MAPPER

    @cached_property
    def _topk_indices_buffer(self) -> torch.Tensor:
        """The compressed entries selected for each token, shared by all layers."""
        return torch.empty(
            self.vllm_config.scheduler_config.max_num_batched_tokens,
            self.text_config.index_topk,
            dtype=torch.int32,
        )

    def _bind_compressed_attention(
        self, module: nn.Module, fuser: AttentionFuser, attn: CompressedAttention
    ):
        """Load the sinks and the compressor of `module` into `attn`."""
        if fuser.sinks(module) is not None:
            fuser.set_sinks(module, attn.attn_sink)
            attn.has_sink = True
        if attn.compressor is None:
            return
        compressors = [m for m in module.children() if isinstance(m, KVCompressor)]
        if len(compressors) != 1:
            raise ValueError(
                f"vLLM replaces the KV compressor of {type(module).__name__}, which "
                "needs to be a child with the Transformers kernel layer name "
                f"`{KVCompressor.__name__}`, as DeepSeek-V4 has it from Transformers "
                f"5.28 on. Found {len(compressors)} of them."
            )
        compressors[0].bind(attn)

    @cached_property
    def _is_bidirectional(self) -> bool:
        """Whether this model's layers attend to later positions too."""
        # Some checkpoints make a decoder bidirectional in the config (gte-Qwen2)
        is_bidirectional = getattr(self.text_config, "is_causal", True) is False
        # A VLM's text model may be bidirectional over the multimodal prefix
        is_prefix_lm = self.model_config.is_multimodal_model
        has_encoder = has_bidirectional_attention(self.model) and not is_prefix_lm
        return is_bidirectional or has_encoder

    def _get_attn_cls(self, layer_idx: int) -> type[AttentionLayerBase]:
        """Return the attention class to use for layer `layer_idx`."""
        layer_types = getattr(self.text_config, "layer_types", None) or []
        layer_type = layer_types[layer_idx] if layer_idx < len(layer_types) else None
        if layer_idx not in self.attention_fusers:
            layer = f"{layer_idx} ({layer_type})" if layer_type else str(layer_idx)
            raise ValueError(
                f"Layer {layer} does not dispatch through the Transformers "
                "attention interface and vLLM has no other way to handle it."
            )
        if self._is_bidirectional:
            return EncoderOnlyAttention
        compress_rates = getattr(self.text_config, "compress_rates", None)
        # The sliding window layers of these models share the KV states as well
        if compress_rates and layer_type in (
            "compressed_sparse_attention",
            "heavily_compressed_attention",
            "sliding_attention",
        ):
            if not current_platform.is_cuda():
                raise NotImplementedError(
                    f"Layer {layer_idx} uses `{layer_type}` with compressed KV states, "
                    "which the Transformers modeling backend only supports on CUDA."
                )
            from vllm.models.deepseek_v4.nvidia.compressed_attention import (
                select_compressed_attn_cls,
            )

            return select_compressed_attn_cls(self.vllm_config)
        attn_prefix, attn_fuser = self.attention_fusers[layer_idx]
        if any(isinstance(fuser, MLAFuser) for fuser in self.fusers[attn_prefix]):
            return MLAAttention
        arch_config = self.model_config.model_arch_config[layer_idx]
        if self.model_config.use_mla and arch_config.is_deepseek_mla:
            logger.warning_once(
                "This model uses MLA but `MLAFuser` failed to match and/or fuse %s. "
                "Falling back to full attention with a padded `value` head dimension "
                "for its layers.",
                attn_fuser.source_cls,
            )
        return Attention

    def init_parameters(self, module: nn.Module, dtype: torch.dtype | None = None):
        """If a `parameter` is on the `meta` device, then its parent
        `module` is the original module created by:

        ```python
        with torch.device("meta"):
            self.model: "PreTrainedModel" = AutoModel.from_config(...)
        ```
        """
        device = self.device_config.device

        def _init_parameters(module: nn.Module):
            for name, param in module.named_parameters(recurse=False):
                # Already on device, nothing to do
                if param.device != torch.device("meta"):
                    continue
                # Already a vLLM parameter, nothing to do
                if hasattr(param, "weight_loader"):
                    continue
                param_dtype = dtype or param.dtype
                data = torch.empty_like(param.data, dtype=param_dtype, device=device)
                param = nn.Parameter(data, requires_grad=param.requires_grad)
                setattr(module, name, param)
            for child in module.children():
                _init_parameters(child)

        _init_parameters(module)

    def keep_in_fp32(self, module: nn.Module, prefix: str = ""):
        """Honor `_keep_in_fp32_modules_strict` as `from_pretrained` would.

        `module` is `self.model` or one of its submodules, whose qualname from
        `self.model` is `prefix`."""
        if self.model_config.dtype not in (torch.float16, torch.bfloat16):
            return
        fragments = getattr(self.model, "_keep_in_fp32_modules_strict", None)
        if not fragments:
            return
        pattern = re.compile("|".join(re.escape(f) for f in fragments))
        for name, tensor in named_state(module):
            name = maybe_prefix(prefix, name)
            if not hasattr(tensor, "weight_loader") and pattern.search(name):
                tensor.data = tensor.data.to(torch.float32)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.get_input_embeddings()(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | IntermediateTensors:
        if not self.pp_group.is_first_rank:
            assert intermediate_tensors is not None
            input_ids = None
            inputs_embeds = intermediate_tensors["hidden_states"][None, ...]
            if self._copy_intermediate_hidden_states:
                buffer = self._intermediate_hidden_states_buffer
                buffer[:, : inputs_embeds.shape[1]].copy_(inputs_embeds)
            self._intermediate_hidden_states = inputs_embeds

        # Add batch dimension before entering Transformers model
        if input_ids is not None and input_ids.ndim == 1:
            # [seq_len] -> [1, seq_len]
            input_ids = input_ids[None, ...]
        if inputs_embeds is not None and inputs_embeds.ndim == 2:
            # [seq_len, hidden_size] -> [1, seq_len, hidden_size]
            inputs_embeds = inputs_embeds[None, ...]
        if positions.ndim == 1:
            # [seq_len] -> [1, seq_len]
            positions = positions[None, ...]
        elif self.model_config.uses_mrope:
            # [dims, seq_len] -> [dims, 1, seq_len], contiguous and at a fixed address
            buffer = self.mrope_positions[: positions.numel()]
            positions = buffer.view(len(positions), 1, -1).copy_(positions[:, None])

        # Transformers models expect either input_ids or inputs_embeds, but not both
        if input_ids is not None and inputs_embeds is not None:
            input_ids = None

        self._aux_hidden_states.clear()
        outputs = self.model(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            use_cache=False,
            position_ids=positions,
            return_dict=False,
            **kwargs,
        )
        # Unset so modules which call the layers directly (e.g. MTP) skip the hook
        self._intermediate_hidden_states = None

        # Remove batch dimension after exiting Transformers model
        hidden_states = outputs[0][0, ...]
        aux_hidden_states = [x[0, ...] for x in self._aux_hidden_states]

        if not self.pp_group.is_last_rank:
            return IntermediateTensors(
                {
                    "hidden_states": hidden_states,
                    **self.pack_local_aux_hidden_states(aux_hidden_states),
                }
            )

        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_prefixes=self.ignore_unexpected_prefixes,
            ignore_unexpected_suffixes=self.ignore_unexpected_suffixes,
        )
        # `_apply_conversion_mapping` has already applied the renamings
        mapper = replace(self.hf_to_vllm_mapper, orig_to_new_renaming=[])
        return loader.load_weights(weights, mapper=mapper)

    def _apply_conversion_mapping(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[tuple[str, torch.Tensor]]:
        """Apply the supported Transformers renamings and conversions to the weights."""
        renamings = self.hf_to_vllm_mapper.orig_to_new_renaming
        converters = self.weight_converters
        mapper = replace(self.hf_to_vllm_mapper, orig_to_new_renaming=[])
        pattern_to_converter = {p: c for c in converters for p in c.source_patterns}

        def loaded_by(name: str) -> tuple[nn.Module, ShardIds | None] | None:
            if (result := mapper._map_name_with_shard(name)) is None:
                return None
            fused, shard_id = result
            if is_pp_missing_parameter(fused, self):
                return None
            try:
                module = self.get_submodule(fused.rpartition(".")[0])
            except AttributeError:
                return None
            return module, shard_id

        def get_parameter(name: str) -> torch.Tensor:
            """A tensor with the full output size of the linear that loads `name`,
            which `Split` reads. vLLM's linears keep it when sharded or fused."""
            module, shard_id = loaded_by(name) or (None, None)
            if isinstance(module, LinearBase) and shard_id is None:
                size = module.output_size
            elif isinstance(module, nn.Linear) and shard_id is None:
                size = module.out_features
            elif isinstance(module, QKVParallelLinear) and isinstance(shard_id, str):
                kv_heads = module.total_num_kv_heads
                size = {
                    "q": module.total_num_heads * module.head_size,
                    "k": kv_heads * module.head_size,
                    "v": kv_heads * module.v_head_size,
                }[shard_id]
            elif isinstance(module, MergedColumnParallelLinear) and isinstance(
                shard_id, int
            ):
                size = module.output_sizes[shard_id]
            else:
                raise ValueError(f"Cannot size {name!r} for `Split` from {module}")
            return torch.empty(size, device="meta")

        def split_like_weight(
            name: str, tensor: torch.Tensor
        ) -> dict[str, torch.Tensor] | None:
            """Split another tensor of a module whose weight a converter splits (e.g. a
            quantized checkpoint's `weight_scale`) like the weight, as the vLLM
            parameter it loads into lays it out, or copy it to every piece if that
            parameter has no output dim (e.g. a per-tensor scale). `None` if `name` is
            no such tensor."""
            module, _, param_name = name.rpartition(".")
            if param_name == "weight":
                return None
            weight, pattern = rename_source_key(
                f"{module}.weight", renamings, converters
            )
            if pattern is None or (loader := loaded_by(weight)) is None:
                return None
            targets = pattern_to_converter[pattern].target_patterns
            if len(targets) < 2:
                return None
            if (param := getattr(loader[0], param_name, None)) is None:
                return None
            weight_names = [weight.replace(targets[0], t) for t in targets]
            names = [w.removesuffix("weight") + param_name for w in weight_names]
            dim = getattr(param, "output_dim", None)
            if dim is None or isinstance(param, PerTensorScaleParameter):
                return dict.fromkeys(names, tensor)
            sizes = [get_parameter(w).shape[0] for w in weight_names]
            if isinstance(param, BlockQuantScaleParameter):
                block_size = loader[0].weight_block_size
                sizes = [adjust_block_scale_shard(block_size, s, 0)[0] for s in sizes]
            elif getattr(param, "packed_dim", None) == dim:
                sizes = [param.adjust_shard_indexes_for_packing(s, 0)[0] for s in sizes]
            if sum(sizes) != tensor.shape[dim]:
                raise ValueError(
                    f"Cannot split {name!r} of shape {tuple(tensor.shape)} like its "
                    f"weight, into {sizes} along dim {dim}."
                )
            return dict(zip(names, tensor.split(sizes, dim)))

        # Stands in for the model whose parameters `Split` reads the sizes of
        unfused = SimpleNamespace(get_parameter=get_parameter)
        # Each target collects its sources in its own converter copy, as in Transformers
        pending: dict[str, WeightConverter] = {}
        for name, tensor in weights:
            if (split := split_like_weight(name, tensor)) is not None:
                yield from split.items()
                continue
            renamed, converter_pattern = rename_source_key(name, renamings, converters)
            # Left for the loader to drop or report if no module here loads it
            if converter_pattern is None or (loader := loaded_by(renamed)) is None:
                yield renamed, tensor
                continue
            converter = pattern_to_converter[converter_pattern]
            quant_method = getattr(loader[0], "quant_method", None)
            # Online quantization loads unquantized weights and quantizes them after
            online = getattr(quant_method, "uses_meta_device", False)
            if not isinstance(quant_method, UNQUANTIZED_METHODS) and not online:
                # Unlike a split's (above), a join's other tensors aren't converted
                if len(converter.target_patterns) < 2:
                    raise ValueError(
                        f"Cannot convert {name!r} into {converter.target_patterns}: "
                        "converting quantized tensors is not supported."
                    )
                # A tensor in another dtype isn't quantized like the module (e.g. one
                # the quantization config ignores by its checkpoint name)
                dtype = getattr(getattr(loader[0], "weight", None), "dtype", None)
                if tensor.dtype != dtype:
                    raise ValueError(
                        f"Cannot convert {name!r} ({tensor.dtype}) into "
                        f"{converter.target_patterns}: a quantized module only takes "
                        "a split of a tensor stored like its weight "
                        f"({dtype or 'packed'})."
                    )
            target = pending.setdefault(renamed, deepcopy(converter))
            target.add_tensor(renamed, name, converter_pattern, tensor)
            if len(target.collected_tensors) == len(converter.source_patterns):
                converted = pending.pop(renamed).convert(renamed, unfused, self.config)
                yield from converted.items()

    def _drop_ignored_unexpected(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[tuple[str, torch.Tensor]]:
        """Drop weights matching `_keys_to_ignore_on_load_unexpected`.

        Transformers merges these up without prefixes, so a match is only dropped if
        it has nowhere to go. Like Transformers, the patterns match renamed keys.
        Parameters are read at load time, after fusers and pipeline parallelism have
        renamed or removed them."""
        pattern = re.compile("|".join(self.model._keys_to_ignore_on_load_unexpected))
        expected = {name for name, _ in named_state(self)}
        mapper = replace(self.hf_to_vllm_mapper, orig_to_new_renaming=[])
        for name, weight in weights:
            if not pattern.search(name) or mapper.map_name(name) in expected:
                yield name, weight

    @staticmethod
    def check_version(min_version: str, feature: str):
        installed = Version(transformers.__version__)
        required = Version(min_version)
        if installed < required:
            raise ImportError(
                f"Transformers modeling backend requires transformers>={required} "
                f"for {feature}, but got {installed}"
            )

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        self._set_aux_hidden_state_layers(layers)
        for layer in self.aux_hidden_state_layers:
            # The input to a layer is the output of the layer before it
            module = self.model.get_submodule(self._layer_names[max(layer - 1, 0)])
            if isinstance(module, PPMissingLayer):
                continue
            if layer == 0:
                module.register_forward_pre_hook(
                    self._record_layer_input, with_kwargs=True
                )
            else:
                module.register_forward_hook(self._record_layer_output)

    def _record_layer_input(self, module, args, kwargs) -> None:
        hidden_states = args[0] if args else kwargs["hidden_states"]
        self._aux_hidden_states.append(hidden_states)

    def _record_layer_output(self, module, args, output) -> None:
        hidden_states = output[0] if isinstance(output, tuple) else output
        # Later fused layers can update the same storage in place.
        self._aux_hidden_states.append(hidden_states.clone())

    def get_eagle3_default_aux_hidden_state_layers(self) -> tuple[int, ...]:
        num_layers = self.text_config.num_hidden_layers
        return (2, num_layers // 2, num_layers - 3)
