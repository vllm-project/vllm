# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import dataclasses
import glob
import json
import os
import time
from collections.abc import Callable, Generator, Iterable
from typing import TYPE_CHECKING, NamedTuple, cast

import torch
from safetensors import safe_open
from torch import nn
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME

from vllm.config import (
    ModelConfig,
    get_current_vllm_config,
    get_current_vllm_config_or_none,
)
from vllm.config.load import LoadConfig
from vllm.distributed.eplb.initial_placement import (
    EpWeightPlan,
    ExpertLayout,
    get_expert_layout,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import StackedColumnParallelLinear
from vllm.model_executor.layers.quantization.kv_cache import BaseKVCacheMethod
from vllm.model_executor.layers.quantization.torchao import torchao_version_at_least
from vllm.model_executor.model_loader.base_loader import BaseModelLoader
from vllm.model_executor.model_loader.ep_weight_filter import (
    LocalExpertIds,
    compute_eplb_local_expert_ids,
    compute_local_expert_ids,
)
from vllm.model_executor.model_loader.weight_utils import (
    download_safetensors_index_file_from_hf,
    download_weights_from_hf,
    fastsafetensors_weights_iterator,
    filter_duplicate_safetensors_files,
    filter_files_not_needed_for_inference,
    filter_mm_encoder_only_safetensors_files,
    filter_safetensors_files_by_weight_name,
    get_quant_config,
    get_safetensors_files_in_index,
    instanttensor_weights_iterator,
    maybe_download_from_modelscope,
    multi_thread_pt_weights_iterator,
    multi_thread_safetensors_weights_iterator,
    np_cache_weights_iterator,
    pt_weights_iterator,
    record_checkpoint_files,
    resolve_mm_encoder_only_lm_prefixes,
    safetensors_weights_iterator,
)
from vllm.tracing import instrument
from vllm.transformers_utils.repo_utils import list_filtered_repo_files

if TYPE_CHECKING:
    from vllm.model_executor.models.utils import WeightsMapper

logger = init_logger(__name__)

# fbgemm_fp8 builds input_scale_ub from its config; checkpoints do not carry it.
_CONFIG_BUILT_PARAMS = ("input_scale_ub",)


class _PreparedSource(NamedTuple):
    source: DefaultModelLoader.Source
    folder: str
    files: list[str]
    use_safetensors: bool
    index_path: str | None


def _load_router_weights(
    files: list[str], layout: ExpertLayout, *, index_path: str | None = None
) -> dict[int, torch.Tensor]:
    """Read routed gate rows from the loader's selected safetensors shards."""
    wanted = {
        prefix.format(lid) + ".gate.weight": lid
        for lid in layout.layer_ids
        for prefix in layout.raw_prefixes
    }
    by_file: dict[str, list[str]] | None = None
    if index_path and os.path.isfile(index_path):
        folder = os.path.dirname(index_path)
        with open(index_path) as f:
            index = json.load(f)["weight_map"]
        by_file = {}
        for key in wanted.keys() & index.keys():
            path = os.path.normpath(os.path.join(folder, index[key]))
            by_file.setdefault(path, []).append(key)

    raw = {}
    for path in files:
        name = os.path.normpath(path)
        if by_file is not None and name not in by_file:
            continue
        with safe_open(path, framework="pt", device="cpu") as shard:
            keys = (
                by_file[name] if by_file is not None else wanted.keys() & shard.keys()
            )
            for key in keys:
                raw[key] = shard.get_slice(key)[: layout.num_routed_experts]

    # Prefer the first matching prefix regardless of shard order.
    weights = {}
    for key, lid in wanted.items():
        if key in raw:
            weights.setdefault(lid, raw[key])
    for lid in layout.layer_ids:
        if lid not in weights:
            raise ValueError(f"No router weight for layer {lid}")
    return weights


class DefaultModelLoader(BaseModelLoader):
    """Model loader that can load different file types from disk."""

    supports_ep_weight_plan = True

    # default number of thread when enable multithread weight loading
    DEFAULT_NUM_THREADS = 8

    @dataclasses.dataclass(slots=True)
    class Source:
        """A source for weights."""

        model_or_path: str
        """The model ID or path."""

        revision: str | None
        """The optional model revision."""

        subfolder: str | None = None
        """The subfolder inside the model repo."""

        prefix: str = ""
        """A prefix to prepend to all weights."""

        fall_back_to_pt: bool = True
        """Whether .pt weights can be used."""

        allow_patterns_overrides: list[str] | None = None
        """If defined, weights will load exclusively using these patterns."""

        is_unused_weight: Callable[[str], bool] | None = None
        """If defined, safetensors shards holding only weights whose checkpoint
        name (before *prefix*) it accepts are not read."""

    counter_before_loading_weights: float = 0.0
    counter_after_loading_weights: float = 0.0

    def __init__(self, load_config: LoadConfig):
        super().__init__(load_config)
        self.local_expert_ids: LocalExpertIds | None = None
        self.ep_filter_enabled = False
        # Set in load_weights when --mm-encoder-only; used to drop LM-only shards.
        self._encoder_only_lm_prefixes: tuple[str, ...] | None = None
        self._encoder_only_weights_mapper: WeightsMapper | None = None

        extra_config = load_config.model_loader_extra_config
        if not isinstance(extra_config, dict):
            raise ValueError(
                f"model_loader_extra_config must be a dict for load format "
                f"{load_config.load_format}, got {type(extra_config).__name__}"
            )
        allowed_keys = {
            "enable_multithread_load",
            "num_threads",
            "enable_weights_track",
        }
        unexpected_keys = set(extra_config.keys()) - allowed_keys

        if unexpected_keys:
            raise ValueError(
                f"Unexpected extra config keys for load format "
                f"{load_config.load_format}: "
                f"{unexpected_keys}"
            )

        enable_multithread_load = extra_config.get("enable_multithread_load", False)
        if not isinstance(enable_multithread_load, bool):
            raise ValueError(
                f"enable_multithread_load must be a bool, got "
                f"{type(enable_multithread_load).__name__}"
            )
        num_threads = extra_config.get("num_threads")
        if num_threads is not None and not (
            isinstance(num_threads, int)
            and not isinstance(num_threads, bool)
            and num_threads > 0
        ):
            raise ValueError(
                f"num_threads must be a positive integer, got {num_threads!r}"
            )

        self.enable_weights_track: bool | None = extra_config.get(
            "enable_weights_track", None
        )

        # The multi-thread loader ignores safetensors_load_strategy, so reject
        # the combination instead of silently dropping the requested strategy.
        if extra_config.get("enable_multithread_load") and (
            load_config.safetensors_load_strategy not in (None, "lazy")
        ):
            raise ValueError(
                "enable_multithread_load does not support "
                "safetensors_load_strategy="
                f"{load_config.safetensors_load_strategy!r}; the multi-thread "
                "loader only implements the default lazy strategy."
            )

    def _prepare_weights(
        self,
        model_name_or_path: str,
        subfolder: str | None,
        revision: str | None,
        fall_back_to_pt: bool,
        allow_patterns_overrides: list[str] | None,
    ) -> tuple[str, list[str], bool, str]:
        """Prepare weights for the model.

        If the model is not local, it will be downloaded."""
        model_name_or_path = (
            maybe_download_from_modelscope(model_name_or_path, revision)
            or model_name_or_path
        )

        is_local = os.path.isdir(model_name_or_path)
        load_format = self.load_config.load_format
        use_safetensors = False
        index_file = SAFE_WEIGHTS_INDEX_NAME

        # First check for 'auto' format that mistral files format are present.
        # This is to load mistral models with official format by default.
        if load_format == "auto":
            load_format = (
                "mistral"
                if len(
                    list_filtered_repo_files(
                        model_name_or_path=model_name_or_path,
                        allow_patterns=["consolidated*.safetensors"],
                        revision=revision,
                    )
                )
                > 0
                else "hf"
            )

        # Some quantized models use .pt files for storing the weights.
        if load_format == "hf":
            allow_patterns = ["*.safetensors", "*.bin"]
        elif (
            load_format == "safetensors"
            or load_format == "fastsafetensors"
            or load_format == "instanttensor"
        ):
            use_safetensors = True
            allow_patterns = ["*.safetensors"]
        elif load_format == "mistral":
            use_safetensors = True
            allow_patterns = ["consolidated*.safetensors"]
            index_file = "consolidated.safetensors.index.json"
        elif load_format == "pt":
            allow_patterns = ["*.pt"]
        elif load_format == "npcache":
            allow_patterns = ["*.bin"]
        else:
            raise ValueError(f"Unknown load_format: {load_format}")

        # Don't fall back to .pt for explicit safetensors formats; otherwise a
        # .pt file is matched and later opened as safetensors.
        if fall_back_to_pt and not use_safetensors:
            allow_patterns += ["*.pt"]

        if allow_patterns_overrides is not None:
            allow_patterns = allow_patterns_overrides

        if not is_local:
            hf_folder = download_weights_from_hf(
                model_name_or_path,
                self.load_config.download_dir,
                allow_patterns,
                revision,
                subfolder=subfolder,
                ignore_patterns=self.load_config.ignore_patterns,
            )
        else:
            hf_folder = model_name_or_path

        if subfolder is not None:
            hf_folder = os.path.join(hf_folder, subfolder)

        hf_weights_files: list[str] = []
        for pattern in allow_patterns:
            hf_weights_files += glob.glob(os.path.join(hf_folder, pattern))
            if (
                not hf_weights_files
                and allow_patterns_overrides is None
                and pattern.endswith(".safetensors")
            ):
                # The index may list shards in a subdirectory, like tensors/.
                # A Hub snapshot has them without the index if the repo
                # listing failed or the model is in a subfolder.
                if (
                    not is_local
                    and not os.path.isfile(os.path.join(hf_folder, index_file))
                    and any(
                        glob.iglob(
                            os.path.join(hf_folder, "**", pattern), recursive=True
                        )
                    )
                ):
                    download_safetensors_index_file_from_hf(
                        model_name_or_path,
                        index_file,
                        cache_dir=self.load_config.download_dir,
                        subfolder=subfolder,
                        revision=revision,
                    )
                index_files = get_safetensors_files_in_index(hf_folder, index_file)
                hf_weights_files = [f for f in index_files or () if os.path.isfile(f)]
            if len(hf_weights_files) > 0:
                if pattern.endswith(".safetensors"):
                    use_safetensors = True
                break

        if use_safetensors:
            # For models like Mistral-7B-Instruct-v0.3
            # there are both sharded safetensors files and a consolidated
            # safetensors file. Using both breaks.
            # Here, we download the `model.safetensors.index.json` and filter
            # any files not found in the index.
            if (
                not is_local
                and len(hf_weights_files) > 1
                and not os.path.isfile(os.path.join(hf_folder, index_file))
            ):
                download_safetensors_index_file_from_hf(
                    model_name_or_path,
                    index_file,
                    cache_dir=self.load_config.download_dir,
                    subfolder=subfolder,
                    revision=revision,
                )
            # only filter the weights from index without explicit allow patterns
            if allow_patterns_overrides is None:
                hf_weights_files = filter_duplicate_safetensors_files(
                    hf_weights_files, hf_folder, index_file
                )
        else:
            hf_weights_files = filter_files_not_needed_for_inference(hf_weights_files)

        if len(hf_weights_files) == 0:
            raise RuntimeError(
                f"Cannot find any model weights with `{model_name_or_path}`"
            )

        return hf_folder, hf_weights_files, use_safetensors, index_file

    def _prepare_source(self, source: Source) -> _PreparedSource:
        hf_folder, hf_weights_files, use_safetensors, index_file = (
            self._prepare_weights(
                source.model_or_path,
                source.subfolder,
                source.revision,
                source.fall_back_to_pt,
                source.allow_patterns_overrides,
            )
        )
        if (
            self._encoder_only_lm_prefixes is not None
            and use_safetensors
            and hf_weights_files
        ):
            hf_weights_files = filter_mm_encoder_only_safetensors_files(
                hf_weights_files,
                hf_folder,
                index_file,
                self._encoder_only_lm_prefixes,
                weights_mapper=self._encoder_only_weights_mapper,
            )
            if not hf_weights_files:
                raise RuntimeError(
                    "mm-encoder-only shard filter removed all weight files for "
                    f"`{source.model_or_path}`; check language_model prefixes "
                    f"{self._encoder_only_lm_prefixes}"
                )
        if source.is_unused_weight is not None and use_safetensors:
            hf_weights_files = filter_safetensors_files_by_weight_name(
                hf_weights_files, source.is_unused_weight
            )
        if self.load_config.release_weight_page_cache:
            record_checkpoint_files(hf_weights_files)
        index_path = (
            os.path.join(hf_folder, index_file)
            if source.allow_patterns_overrides is None
            else None
        )
        return _PreparedSource(
            source, hf_folder, hf_weights_files, use_safetensors, index_path
        )

    def _get_weights_iterator(
        self, source: Source | _PreparedSource
    ) -> Generator[tuple[str, torch.Tensor], None, None]:
        """Get an iterator for the model weights based on the load format."""
        if not isinstance(source, _PreparedSource):
            source = self._prepare_source(source)
        source, hf_folder, hf_weights_files, use_safetensors, _ = source
        extra_config = self.load_config.model_loader_extra_config
        if self.load_config.load_format == "npcache":
            # Currently np_cache only support *.bin checkpoints
            assert use_safetensors is False
            weights_iterator = np_cache_weights_iterator(
                source.model_or_path,
                self.load_config.download_dir,
                hf_folder,
                hf_weights_files,
                self.load_config.use_tqdm_on_load,
            )
        elif use_safetensors:
            if self.load_config.load_format == "fastsafetensors":
                weights_iterator = fastsafetensors_weights_iterator(
                    hf_weights_files,
                    self.load_config.use_tqdm_on_load,
                )
            elif self.load_config.load_format == "instanttensor":
                vllm_config = get_current_vllm_config_or_none()
                engram_config = vllm_config.engram_config if vllm_config else None
                weights_iterator = instanttensor_weights_iterator(
                    hf_weights_files,
                    self.load_config.use_tqdm_on_load,
                    local_expert_ids=self.local_expert_ids,
                    ep_filter_enabled=self.ep_filter_enabled,
                    load_engram_on_cpu=bool(
                        engram_config and engram_config.cpu_offload
                    ),
                )
            else:
                if extra_config.get("enable_multithread_load"):
                    weights_iterator = multi_thread_safetensors_weights_iterator(
                        hf_weights_files,
                        self.load_config.use_tqdm_on_load,
                        max_workers=extra_config.get(
                            "num_threads", self.DEFAULT_NUM_THREADS
                        ),
                        shuffle_safetensors_files=(
                            self.load_config.shuffle_safetensors_files
                        ),
                    )
                else:
                    weights_iterator = safetensors_weights_iterator(
                        hf_weights_files,
                        self.load_config.use_tqdm_on_load,
                        self.load_config.safetensors_load_strategy,
                        local_expert_ids=self.local_expert_ids,
                        safetensors_prefetch_num_threads=(
                            self.load_config.safetensors_prefetch_num_threads
                        ),
                        safetensors_prefetch_block_size=(
                            self.load_config.safetensors_prefetch_block_size
                        ),
                        shuffle_safetensors_files=(
                            self.load_config.shuffle_safetensors_files
                        ),
                    )
        else:
            if extra_config.get("enable_multithread_load"):
                weights_iterator = multi_thread_pt_weights_iterator(
                    hf_weights_files,
                    self.load_config.use_tqdm_on_load,
                    self.load_config.pt_load_map_location,
                    max_workers=extra_config.get(
                        "num_threads", self.DEFAULT_NUM_THREADS
                    ),
                )
            else:
                weights_iterator = pt_weights_iterator(
                    hf_weights_files,
                    self.load_config.use_tqdm_on_load,
                    self.load_config.pt_load_map_location,
                )

        if self.counter_before_loading_weights == 0.0:
            self.counter_before_loading_weights = time.perf_counter()
        # Apply the prefix.
        return ((source.prefix + name, tensor) for (name, tensor) in weights_iterator)

    def _prepare_primary(
        self, model_config: ModelConfig, model: nn.Module
    ) -> _PreparedSource:
        primary_weights = DefaultModelLoader.Source(
            model_config.model,
            model_config.revision,
            prefix="",
            fall_back_to_pt=getattr(model, "fall_back_to_pt_during_load", True),
            allow_patterns_overrides=getattr(model, "allow_patterns_overrides", None),
            is_unused_weight=getattr(model, "is_unused_checkpoint_weight", None),
        )
        return self._prepare_source(primary_weights)

    def get_all_weights(
        self,
        model_config: ModelConfig,
        model: nn.Module,
        *,
        primary: _PreparedSource | None = None,
    ) -> Generator[tuple[str, torch.Tensor], None, None]:
        yield from self._get_weights_iterator(
            primary or self._prepare_primary(model_config, model)
        )

        secondary_weights = cast(
            Iterable[DefaultModelLoader.Source],
            getattr(model, "secondary_weights", ()),
        )
        for source in secondary_weights:
            yield from self._get_weights_iterator(source)

    def download_model(self, model_config: ModelConfig) -> None:
        self._prepare_weights(
            model_name_or_path=model_config.model,
            subfolder=None,
            revision=model_config.revision,
            fall_back_to_pt=True,
            allow_patterns_overrides=None,
        )

    def _init_mm_encoder_only_weight_filter(
        self, model: nn.Module, model_config: ModelConfig
    ) -> None:
        """Skip pure language-model safetensors shards under --mm-encoder-only."""
        mm_config = model_config.multimodal_config
        if mm_config is None or not mm_config.mm_encoder_only:
            self._encoder_only_lm_prefixes = None
            self._encoder_only_weights_mapper = None
            return

        # Derive from _language_model_names. Qwen nested/flat keys are classified
        # via the mapper when filtering shards.
        self._encoder_only_lm_prefixes = resolve_mm_encoder_only_lm_prefixes(
            getattr(model, "_language_model_names", None)
        )
        self._encoder_only_weights_mapper = cast(
            "WeightsMapper | None", getattr(model, "hf_to_vllm_mapper", None)
        )

    def _init_ep_weight_filter(
        self,
        model: nn.Module,
        model_config: ModelConfig,
        *,
        plan: EpWeightPlan | None = None,
    ) -> None:
        """Compute local expert ids for EP weight filtering.

        When expert parallelism is active, each rank only needs a subset of
        expert weights.  By computing the set upfront we can skip non-local
        expert tensors *before* reading them from disk.
        """
        vllm_config = get_current_vllm_config()
        parallel_config = vllm_config.parallel_config

        if not (
            model_config.is_moe
            and parallel_config.enable_expert_parallel
            and parallel_config.enable_ep_weight_filter
        ):
            return

        num_experts = model_config.get_num_experts()
        if num_experts <= 0:
            return

        # EP size/rank computation mirrors FusedMoEParallelConfig.make():
        #   ep_size = dp_size * pcp_size * tp_size (flattened)
        #   ep_rank = dp_rank * pcp_size * tp_size + pcp_rank * tp_size + tp_rank
        from vllm.distributed import (
            get_dp_group,
            get_pcp_group,
            get_tensor_model_parallel_rank,
        )

        dp_size = parallel_config.data_parallel_size
        tp_size = parallel_config.tensor_parallel_size
        pcp_size = parallel_config.prefill_context_parallel_size
        dp_rank = get_dp_group().rank_in_group if dp_size > 1 else 0
        tp_rank = get_tensor_model_parallel_rank() if tp_size > 1 else 0
        pcp_rank = get_pcp_group().rank_in_group if pcp_size > 1 else 0
        ep_size = dp_size * pcp_size * tp_size
        ep_rank = dp_rank * pcp_size * tp_size + pcp_rank * tp_size + tp_rank

        # From the config alone, so that every rank agrees on it: the layout
        # check below can differ across pipeline stages.
        self.ep_filter_enabled = ep_size > 1 and not parallel_config.enable_elastic_ep

        if plan is not None:
            self.local_expert_ids = plan.local_expert_ids(ep_rank)
            return
        if parallel_config.enable_eplb:
            # Redundant slots replicate experts from other ranks' shards, so
            # filter by the initial EPLB placement instead of the EP shard.
            if parallel_config.enable_elastic_ep:
                # Padded capacity and a placement that evolves at runtime.
                return
            num_redundant_experts = parallel_config.eplb_config.num_redundant_experts
            # The set comes from the config; skipping is only safe when the
            # model allocated exactly that layout.
            from vllm.model_executor.models.interfaces import (
                get_mixture_of_experts_model,
            )

            moe_model = get_mixture_of_experts_model(model)
            layout = (
                getattr(moe_model, "num_logical_experts", None),
                getattr(moe_model, "num_physical_experts", None),
            )
            expected_layout = (num_experts, num_experts + num_redundant_experts)
            if layout != expected_layout:
                logger.warning_once(
                    "EP weight filter disabled: EPLB expert layout "
                    "(logical, physical)=%s does not match the expected %s.",
                    layout,
                    expected_layout,
                )
                return
            self.local_expert_ids = compute_eplb_local_expert_ids(
                num_experts,
                num_redundant_experts,
                ep_size,
                ep_rank,
            )
        else:
            self.local_expert_ids = compute_local_expert_ids(
                num_experts,
                ep_size,
                ep_rank,
                placement=parallel_config.expert_placement_strategy,
            )
        if self.local_expert_ids is not None:
            logger.info_once(
                "EP weight filter: ep_size=%d, ep_rank=%d, loading %d/%d experts",
                ep_size,
                ep_rank,
                len(self.local_expert_ids),
                num_experts,
            )

    @instrument(span_name="Load weights")
    def load_weights(self, model: nn.Module, model_config: ModelConfig) -> None:
        if model_config.quantization == "torchao":
            quant_config = get_quant_config(model_config, self.load_config)
            if (
                hasattr(quant_config, "is_checkpoint_torchao_serialized")
                and quant_config.is_checkpoint_torchao_serialized
                and torchao_version_at_least("0.15.0")
            ):
                self.load_config.safetensors_load_strategy = "torchao"

        self._init_mm_encoder_only_weight_filter(model, model_config)
        layout = get_expert_layout(model, get_current_vllm_config())
        plan = None
        if layout is not None:
            from vllm.distributed.eplb.init_disperse import compute_initial_placement
            from vllm.distributed.parallel_state import get_ep_group

            primary = self._prepare_primary(model_config, model)
            if not primary.use_safetensors:
                raise ValueError("Covariance initial placement requires safetensors")
            routers = {}
            if get_ep_group().rank_in_group == 0:
                routers = _load_router_weights(
                    primary.files, layout, index_path=primary.index_path
                )
            placement = compute_initial_placement(routers, layout)
            del routers
            plan = EpWeightPlan.from_placement(placement, layout)
            layout.owner.ep_weight_plan = plan
            weights = self.get_all_weights(model_config, model, primary=primary)
        else:
            weights = self.get_all_weights(model_config, model)
        self._init_ep_weight_filter(model, model_config, plan=plan)
        loaded_weights = model.load_weights(weights)

        self.counter_after_loading_weights = time.perf_counter()
        logger.info_once(
            "Loading weights took %.2f seconds",
            self.counter_after_loading_weights - self.counter_before_loading_weights,
        )
        # We only enable strict check for non-quantized models
        # that have loaded weights tracking by default.
        default_enable_weights_track = (
            model_config.quantization is None and loaded_weights is not None
        )
        enable_weights_track = (
            self.enable_weights_track
            if self.enable_weights_track is not None
            else default_enable_weights_track
        )
        if enable_weights_track:
            self.track_weights_loading(
                model, loaded_weights, quantized=model_config.quantization is not None
            )

    def track_weights_loading(
        self,
        model: nn.Module,
        loaded_weights: set[str] | None,
        quantized: bool = False,
    ) -> None:
        weights_to_load = {name for name, _ in model.named_parameters()}
        if loaded_weights is not None:
            for name, module in model.named_modules():
                if isinstance(module, StackedColumnParallelLinear):
                    weights_to_load.update(
                        f"{name}.{shard_id}" for shard_id in module.pop_missing_shards()
                    )
                # ignore online quantization scales
                quant_method = getattr(module, "quant_method", None)
                has_online_quant = getattr(quant_method, "uses_meta_device", False)
                has_postprocess_quant = getattr(
                    quant_method, "process_weights_after_loading", None
                )
                # ignore kv_cache scale and online quant scale,
                # which can be missing in checkpoints
                if has_online_quant or has_postprocess_quant:
                    for param_name, param in module.named_parameters():
                        # On a quantized model, every parameter has to come from
                        # the checkpoint except those a checkpoint cannot carry:
                        # - online quantization (uses_meta_device) quantizes the
                        #   weights while loading, so its parameters do not map
                        #   to checkpoint tensors;
                        # - KV-cache quantization parameters (BaseKVCacheMethod)
                        #   fall back to defaults when a checkpoint has none;
                        # - empty placeholders hold no data, e.g. the qzeros
                        #   moe_wna16 registers for symmetric GPTQ;
                        # - _CONFIG_BUILT_PARAMS come from the quantization config.
                        # Unquantized models, where this check runs by default,
                        # keep the module-wide exemption.
                        if (
                            quantized
                            and not has_online_quant
                            and not isinstance(quant_method, BaseKVCacheMethod)
                            and param.numel() > 0
                            and param_name.rsplit(".", 1)[-1]
                            not in _CONFIG_BUILT_PARAMS
                        ):
                            continue
                        full_name = f"{name}.{param_name}" if name else param_name
                        loaded_weights.add(full_name)
            weights_not_loaded = weights_to_load - loaded_weights
            if weights_not_loaded:
                raise ValueError(
                    "Following weights were not initialized from "
                    f"checkpoint: {weights_not_loaded}"
                )
