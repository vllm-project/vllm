# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import os
import posixpath
import tempfile
from collections.abc import Callable, Generator, Iterator
from typing import Any
from urllib.parse import urlsplit

import torch
from torch import nn
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME

from vllm.config import ModelConfig, get_current_vllm_config_or_none
from vllm.config.load import LoadConfig
from vllm.distributed import get_ep_group, get_world_group, in_single_pp_stage
from vllm.logger import init_logger
from vllm.model_executor.model_loader.base_loader import BaseModelLoader
from vllm.model_executor.model_loader.ep_weight_filter import compute_local_expert_ids
from vllm.model_executor.model_loader.weight_utils import (
    download_safetensors_index_file_from_hf,
    download_weights_from_hf,
    filter_safetensors_files_by_weight_name,
    runai_safetensors_weights_iterator,
)
from vllm.transformers_utils.repo_utils import resolve_revision
from vllm.transformers_utils.runai_utils import (
    is_runai_obj_uri,
    list_safetensors,
    runai_pull_files,
)

logger = init_logger(__name__)


def _get_remote_checkpoint_keys(files: list[str]) -> list[list[str]]:
    from runai_model_streamer import DistributedStreamer
    from runai_model_streamer.safetensors_streamer.safetensors_pytorch import (
        prepare_request,
    )

    # RunAI's metadata reader uses header ranges and the streamer's backend.
    with DistributedStreamer() as streamer:
        metadata = prepare_request(streamer, files, None)
    return [[tensor.name for tensor in tensors] for _, tensors, _ in metadata]


def _filter_remote_weights(
    files: list[str],
    source: str,
    is_unused_weight: Callable[[str], bool],
) -> list[str]:
    try:
        with tempfile.TemporaryDirectory() as directory:
            # Backends may match the full object key, not its basename.
            index_key = posixpath.join(
                urlsplit(source).path.strip("/"), SAFE_WEIGHTS_INDEX_NAME
            )
            runai_pull_files(
                source.rstrip("/") + "/",
                directory,
                allow_pattern=[index_key, SAFE_WEIGHTS_INDEX_NAME],
            )
            with open(os.path.join(directory, SAFE_WEIGHTS_INDEX_NAME)) as index:
                weight_map = json.load(index)["weight_map"]
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError("Empty or invalid weight map")
        if any(
            not isinstance(name, str)
            or not isinstance(shard, str)
            or not shard
            or posixpath.isabs(shard)
            or posixpath.normpath(shard) != shard
            or shard in (".", "..")
            or shard.startswith("../")
            for name, shard in weight_map.items()
        ):
            raise ValueError("Invalid checkpoint index entry")
    except Exception:
        # Optional metadata must not make an otherwise loadable model fail.
        # Model-rule and tensor-read errors remain outside this boundary.
        logger.warning(
            "Cannot use checkpoint index for RunAI shard selection; "
            "keeping the original file list"
        )
        return files

    # Unindexed files cannot be excluded using this metadata.
    root = source.rstrip("/") + "/"
    indexed = {root + shard for shard in weight_map.values()}
    needed = {
        root + shard for name, shard in weight_map.items() if not is_unused_weight(name)
    }
    if not needed.issubset(files):
        logger.warning(
            "Checkpoint index references missing required RunAI shards; "
            "keeping the original file list"
        )
        return files
    kept = [path for path in files if path not in indexed or path in needed]
    excluded = [path for path in files if path not in kept]
    if excluded and kept:
        try:
            headers = _get_remote_checkpoint_keys(excluded)
            if len(headers) != len(excluded):
                raise ValueError("Incomplete checkpoint headers")
        except Exception:
            logger.warning(
                "Cannot verify excluded RunAI shard headers; "
                "keeping the original file list"
            )
            return files
        # A stale index can omit wanted tensors inside an indexed shard.
        if any(not is_unused_weight(name) for names in headers for name in names):
            logger.warning(
                "Checkpoint index disagrees with RunAI shard headers; "
                "keeping the original file list"
            )
            return files
    return kept or files


def _get_ep_weight_filter(model: nn.Module) -> Callable[[str], bool] | None:
    """Build a filter only for a model that declares its checkpoint mapping."""
    config = get_current_vllm_config_or_none()
    if config is None:
        return None
    parallel = config.parallel_config
    if (
        not parallel.enable_ep_weight_filter
        or not parallel.enable_expert_parallel
        or parallel.enable_eplb
        or parallel.enable_elastic_ep
    ):
        return None

    # A subclass can override load_weights and interpret raw names differently.
    get_mapper = type(model).__dict__.get("get_runai_ep_weight_mapper")
    if get_mapper is None:
        return None
    mapper = get_mapper(model)
    if mapper is None or mapper.weights_transforms:
        return None

    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

    try:
        ep_group = get_ep_group()
    except AssertionError:
        return None
    ep_size, ep_rank = ep_group.world_size, ep_group.rank_in_group
    if ep_size <= 1:
        return None

    nonlocal_weights: set[str] = set()
    for name, layer in model.named_modules():
        if type(layer) is not RoutedExperts:
            continue
        # The module path is relative to this model. The runtime layer name
        # can also include a namespace such as "draft_model".
        prefix = name.removesuffix(".routed_experts")
        if (
            prefix == name
            or not prefix.endswith(".experts")
            or f"{prefix}.".count("experts.") != 1
            or (
                layer.layer_name != prefix
                and not layer.layer_name.endswith(f".{prefix}")
            )
        ):
            continue
        moe = layer.moe_config
        placement = layer.expert_map_manager
        num_experts = moe.num_logical_experts
        expert_map = placement.expert_map
        if (
            not placement.use_ep
            or (placement.ep_size, placement.ep_rank) != (ep_size, ep_rank)
            or moe.moe_parallel_config.enable_eplb
            or num_experts <= 0
            or moe.num_experts != num_experts
            or placement.num_fused_shared_experts
            or placement.placement_strategy not in ("linear", "round_robin")
            or expert_map is None
            or expert_map.shape != (num_experts,)
            or expert_map.device.type == "meta"
            or (layer.quant_config and layer.quant_config.get_name() == "gpt_oss_mxfp4")
        ):
            continue

        local_ids = compute_local_expert_ids(
            num_experts, ep_size, ep_rank, placement.placement_strategy
        )
        if local_ids is None or local_ids != {
            idx for idx, slot in enumerate(expert_map.tolist()) if slot != -1
        }:
            continue
        parent = prefix.removesuffix("experts")
        for _, checkpoint_prefix, expert_id, _ in layer.get_expert_mapping():
            if expert_id not in local_ids:
                for suffix in ("weight", "weight_packed"):
                    nonlocal_weights.add(f"{parent}{checkpoint_prefix}{suffix}")
    if not nonlocal_weights:
        return None

    def should_skip(name: str) -> bool:
        return (
            name.endswith((".weight", ".weight_packed"))
            and ".experts." in name
            and mapper.map_name(name) in nonlocal_weights
        )

    return should_skip


def _load_filtered_weights(
    model: nn.Module,
    weights: Iterator[tuple[str, torch.Tensor]],
    should_skip: Callable[[str], bool],
) -> None:
    started = False
    skipped = 0

    def local_weights() -> Generator[tuple[str, torch.Tensor], None, None]:
        nonlocal started, skipped
        started = True
        for name, tensor in weights:
            if should_skip(name):
                skipped += 1
            else:
                yield name, tensor

    model.load_weights(local_weights())
    if started:
        # Finish an active stream even if the model stopped consuming it.
        # A model that ignores the iterator must not start a RunAI stream.
        for _ in weights:
            pass
        logger.info(
            "RunAI EP weight filter: skipped %d non-local expert weights", skipped
        )


class RunaiModelStreamerLoader(BaseModelLoader):
    """Model loader that can load safetensors
    files from local FS, S3, GCS, or Azure Blob Storage.
    """

    def __init__(self, load_config: LoadConfig):
        super().__init__(load_config)

        self._is_distributed: bool = False
        if load_config.model_loader_extra_config:
            extra_config = load_config.model_loader_extra_config

            allowed_keys = {"distributed", "concurrency", "memory_limit"}
            if unexpected_keys := set(extra_config) - allowed_keys:
                raise ValueError(
                    "Unexpected extra config keys for runai_streamer: "
                    f"{unexpected_keys}"
                )

            if "distributed" in extra_config:
                distributed = extra_config["distributed"]
                if not isinstance(distributed, bool):
                    raise ValueError(f"distributed must be a bool, got {distributed!r}")
                self._is_distributed = distributed

            # Validate every value before mutating os.environ, so a later
            # invalid key cannot leave an earlier one partially applied.
            env_updates: dict[str, str] = {}
            if "concurrency" in extra_config:
                concurrency = extra_config["concurrency"]
                if (
                    isinstance(concurrency, bool)
                    or not isinstance(concurrency, int)
                    or concurrency <= 0
                ):
                    raise ValueError(
                        f"concurrency must be a positive integer, got {concurrency!r}"
                    )
                env_updates["RUNAI_STREAMER_CONCURRENCY"] = str(concurrency)

            if "memory_limit" in extra_config:
                memory_limit = extra_config["memory_limit"]
                if (
                    isinstance(memory_limit, bool)
                    or not isinstance(memory_limit, int)
                    or memory_limit < -1
                ):
                    raise ValueError(
                        f"memory_limit must be an integer >= -1, got {memory_limit!r}"
                    )
                env_updates["RUNAI_STREAMER_MEMORY_LIMIT"] = str(memory_limit)
            os.environ.update(env_updates)

            runai_streamer_s3_endpoint = os.getenv("RUNAI_STREAMER_S3_ENDPOINT")
            aws_endpoint_url = os.getenv("AWS_ENDPOINT_URL")
            if runai_streamer_s3_endpoint is None and aws_endpoint_url is not None:
                os.environ["RUNAI_STREAMER_S3_ENDPOINT"] = aws_endpoint_url

    def _prepare_weights(
        self, model_name_or_path: str, revision: str | None
    ) -> list[str]:
        """Prepare weights for the model.

        If the model is not local, it will be downloaded."""
        is_object_storage_path = is_runai_obj_uri(model_name_or_path)
        is_local = os.path.isdir(model_name_or_path)
        safetensors_pattern = "*.safetensors"
        index_file = SAFE_WEIGHTS_INDEX_NAME

        if not is_local and not is_object_storage_path:
            # `model_weights` can point to another repo than the one `revision` was
            # resolved for, which does not pin this one.
            revision = resolve_revision(model_name_or_path, revision)

        hf_folder = (
            model_name_or_path
            if (is_local or is_object_storage_path)
            else download_weights_from_hf(
                model_name_or_path,
                self.load_config.download_dir,
                [safetensors_pattern],
                revision,
                ignore_patterns=self.load_config.ignore_patterns,
            )
        )
        hf_weights_files = list_safetensors(path=hf_folder)

        if not is_local and not is_object_storage_path:
            download_safetensors_index_file_from_hf(
                model_name_or_path,
                index_file,
                cache_dir=self.load_config.download_dir,
                revision=revision,
            )

        if not hf_weights_files:
            raise RuntimeError(
                f"Cannot find any safetensors model weights with `{model_name_or_path}`"
            )

        return hf_weights_files

    def _get_weights_iterator(
        self,
        model_or_path: str,
        revision: str | None,
        is_unused_weight: Callable[[str], bool] | None = None,
    ) -> Generator[tuple[str, torch.Tensor], None, None]:
        """Get an iterator for the model weights based on the load format."""
        hf_weights_files = self._prepare_weights(model_or_path, revision)
        selected_files = hf_weights_files
        # Other pipeline stages do not load a model built as a single stage, so
        # collectives that include their ranks would hang.
        is_distributed = self._is_distributed and not in_single_pp_stage()
        if is_unused_weight is not None:
            if is_runai_obj_uri(model_or_path):
                selected_files = _filter_remote_weights(
                    hf_weights_files, model_or_path, is_unused_weight
                )
            else:
                selected_files = filter_safetensors_files_by_weight_name(
                    hf_weights_files, is_unused_weight
                )
        if is_distributed and torch.distributed.is_initialized():
            # RunAI broadcasts across node-local or WORLD groups, not just TP.
            # A rank that cannot filter safely keeps the group on the full list.
            group = get_world_group()
            selections: list[Any] = [None] * group.world_size
            torch.distributed.all_gather_object(
                selections, (hf_weights_files, selected_files), group=group.cpu_group
            )
            if all(files == hf_weights_files for files, _ in selections):
                needed = {path for _, selected in selections for path in selected}
                selected_files = [path for path in hf_weights_files if path in needed]
            else:
                # Do not substitute another node's local checkpoint paths.
                selected_files = hf_weights_files
        return runai_safetensors_weights_iterator(
            selected_files, self.load_config.use_tqdm_on_load, is_distributed
        )

    def download_model(self, model_config: ModelConfig) -> None:
        """Download model if necessary."""
        self._prepare_weights(model_config.model, model_config.revision)

    def get_all_weights(
        self,
        model_config: ModelConfig,
        model: nn.Module,
    ) -> Generator[tuple[str, torch.Tensor], None, None]:
        model_weights = model_config.model
        if model_weights_override := model_config.model_weights:
            model_weights = model_weights_override
        yield from self._get_weights_iterator(
            model_weights,
            model_config.revision,
            getattr(model, "is_unused_checkpoint_weight", None),
        )

    def load_weights(self, model: nn.Module, model_config: ModelConfig) -> None:
        """Load weights into a model."""
        weights = self.get_all_weights(model_config, model)
        if (should_skip := _get_ep_weight_filter(model)) is None:
            model.load_weights(weights)
        else:
            _load_filtered_weights(model, weights, should_skip)
