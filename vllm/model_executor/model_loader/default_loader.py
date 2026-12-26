# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import dataclasses
import glob
import os
import time
from collections.abc import Callable, Generator, Iterable
from typing import TYPE_CHECKING, cast

import torch
from torch import nn
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME

from vllm.config import ModelConfig, get_current_vllm_config_or_none
from vllm.config.load import LoadConfig
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import StackedColumnParallelLinear
from vllm.model_executor.layers.quantization.kv_cache import BaseKVCacheMethod
from vllm.model_executor.layers.quantization.torchao import torchao_version_at_least
from vllm.model_executor.model_loader.base_loader import BaseModelLoader
from vllm.model_executor.model_loader.ep_weight_filter import (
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


class DefaultModelLoader(BaseModelLoader):
    """Model loader that can load different file types from disk."""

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
        self.local_expert_ids: set[int] | None = None
        self.ep_filter_enabled = False
        # k31: (lo, hi, num_hidden_layers) of this PP stage's decoder layers.
        self._k31_pp_layer_range: tuple[int, int, int] | None = None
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

    def _get_weights_iterator(
        self, source: Source
    ) -> Generator[tuple[str, torch.Tensor], None, None]:
        """Get an iterator for the model weights based on the load format."""
        extra_config = self.load_config.model_loader_extra_config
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
            if self.load_config.load_format == "fastsafetensors" and (
                self._k31_local_read()
            ):
                # k31 bootslow (12-11): fastsafetensors' ParallelLoader reads
                # whole files and broadcasts them over WORLD (every rank gets
                # every byte: P 528 s, D 330 s). With an EP filter or a PP
                # stage, read only this rank's tensors (InstantTensor,
                # tensor_filter, no collective): the same tensors reach the
                # same weight loaders. Opt-in: VLLM_K31_FST_LOCAL_READ=1.
                weights_iterator = instanttensor_weights_iterator(
                    hf_weights_files,
                    self.load_config.use_tqdm_on_load,
                    local_expert_ids=self.local_expert_ids,
                    ep_filter_enabled=self.ep_filter_enabled,
                    pp_layer_range=self._k31_pp_layer_range,
                )
            elif self.load_config.load_format == "fastsafetensors":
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

    def get_all_weights(
        self,
        model_config: ModelConfig,
        model: nn.Module,
    ) -> Generator[tuple[str, torch.Tensor], None, None]:
        primary_weights = DefaultModelLoader.Source(
            model_config.model,
            model_config.revision,
            prefix="",
            fall_back_to_pt=getattr(model, "fall_back_to_pt_during_load", True),
            allow_patterns_overrides=getattr(model, "allow_patterns_overrides", None),
            is_unused_weight=getattr(model, "is_unused_checkpoint_weight", None),
        )
        yield from self._get_weights_iterator(primary_weights)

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
        self, model: nn.Module, model_config: ModelConfig
    ) -> None:
        """Compute local expert ids for EP weight filtering.

        When expert parallelism is active, each rank only needs a subset of
        expert weights.  By computing the set upfront we can skip non-local
        expert tensors *before* reading them from disk.
        """
        from vllm.config import get_current_vllm_config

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

    def _k31_local_read(self) -> bool:
        """Per-rank filtered reads replace fastsafetensors' broadcast load.

        Opt-in: a read error mid-load cannot fall back to the broadcast load,
        a collective that every rank must join."""
        if os.environ.get("VLLM_K31_FST_LOCAL_READ", "0") != "1":
            return False
        # ep_filter_enabled comes from the config, so every rank takes the
        # same branch (fastsafetensors' broadcast is a collective).
        if (
            self.local_expert_ids is None
            and not self.ep_filter_enabled
            and self._k31_pp_layer_range is None
        ):
            return False
        try:
            import instanttensor  # noqa: F401
        except ImportError:
            logger.warning_once(
                "VLLM_K31_FST_LOCAL_READ: instanttensor is not installed; "
                "keeping the fastsafetensors broadcast load"
            )
            return False
        logger.info_once(
            "VLLM_K31_FST_LOCAL_READ: per-rank filtered reads (InstantTensor, "
            "no broadcast): EP experts %s, PP layers %s, block scales %s",
            "local only" if self.local_expert_ids is not None else "all",
            self._k31_pp_layer_range,
            "local only"
            if os.environ.get("VLLM_K31_EP_FILTER_BLOCK_SCALES", "1") != "0"
            else "all",
        )
        return True

    def _init_k31_pp_layer_filter(
        self, model: nn.Module, model_config: ModelConfig
    ) -> None:
        """Decoder layers this PP stage builds, for reads that skip the rest.

        Layers [start_layer - 1, end_layer + 1) are read: the Kimi PP MoE spill
        builds the MoE half of layer start_layer - 1 on this stage, and one
        layer of margin each side costs little. Indices >= num_hidden_layers
        and names without a layer index are always read."""
        self._k31_pp_layer_range = None
        if os.environ.get("VLLM_K31_PP_LAYER_FILTER", "1") == "0":
            return
        from vllm.distributed import get_pp_group

        try:
            if get_pp_group().world_size <= 1:
                return
        except AssertionError:
            return
        lm = model.get_language_model() if hasattr(model, "get_language_model") else model
        inner = getattr(lm, "model", lm)
        start = getattr(inner, "start_layer", None)
        end = getattr(inner, "end_layer", None)
        n = getattr(model_config.hf_text_config, "num_hidden_layers", None)
        if not (isinstance(start, int) and isinstance(end, int) and isinstance(n, int)):
            return
        self._k31_pp_layer_range = (max(0, start - 1), min(n, end + 1), n)
        logger.info(
            "VLLM_K31_PP_LAYER_FILTER: stage layers [%d, %d) of %d; reading "
            "decoder layers [%d, %d)",
            start, end, n, *self._k31_pp_layer_range[:2],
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

        self._init_ep_weight_filter(model, model_config)
        self._init_k31_pp_layer_filter(model, model_config)
        self._init_mm_encoder_only_weight_filter(model, model_config)

        loaded_weights = model.load_weights(self.get_all_weights(model_config, model))
        try:
            from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
                k31_global_scale_census,
            )

            k31_global_scale_census(model)
        except Exception as e:  # noqa: BLE001  (boot line only)
            logger.warning("k31 EP scale check skipped: %r", e)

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
