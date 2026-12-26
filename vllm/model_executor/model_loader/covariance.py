# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load covariance routers from the default loader's primary checkpoint."""

from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING

from vllm.distributed.eplb.initial_placement import ExpertLayout, get_expert_layout

if TYPE_CHECKING:
    from collections.abc import Generator

    import torch
    from torch import nn

    from vllm.config import ModelConfig, VllmConfig
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader


def covariance_weights(
    loader: DefaultModelLoader,
    model_config: ModelConfig,
    model: nn.Module,
    config: VllmConfig,
) -> Generator[tuple[str, torch.Tensor], None, None]:
    """Resolve the primary shards before the model reads its plan."""
    # Some draft loaders use the target VllmConfig with a separate ModelConfig.
    spec = config.speculative_config
    if (
        spec is not None
        and model_config is spec.draft_model_config
        and model_config is not spec.target_model_config
    ):
        return loader.get_all_weights(model_config, model)

    layout = get_expert_layout(model, config)
    if layout is None:
        return loader.get_all_weights(model_config, model)

    source = loader._primary_source(model_config, model)
    loader.ep_filter_enabled = config.parallel_config.enable_ep_weight_filter
    try:
        primary = primary_weights(loader, source, layout)
    finally:
        # Only the primary iterator uses the target checkpoint's IDs.
        loader.local_expert_ids = None
        loader.ep_filter_enabled = False
    return loader.get_all_weights(model_config, model, primary=primary)


def _load_router_weights(
    files: list[str], layout: ExpertLayout, *, index_path: str | None = None
) -> dict[int, torch.Tensor]:
    """Read routed gate rows from the loader's selected safetensors shards."""
    from safetensors import safe_open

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
            keys = by_file[name] if by_file is not None else wanted
            for key in set(keys).intersection(shard.keys()):
                raw[key] = shard.get_tensor(key)

    # Prefer the first matching prefix regardless of shard order.
    return {lid: raw[key] for key, lid in reversed(wanted.items()) if key in raw}


def primary_weights(
    loader: DefaultModelLoader,
    source: DefaultModelLoader.Source,
    layout: ExpertLayout,
) -> Generator[tuple[str, torch.Tensor], None, None]:
    """Install the plan before the primary iterator captures the EP filter."""
    from vllm.distributed.eplb.init_disperse import compute_initial_placement
    from vllm.distributed.parallel_state import get_ep_group

    def prepare(folder: str, files: list[str], safetensors: bool, index: str) -> None:
        if not safetensors:
            raise ValueError("Covariance initial placement requires safetensors")
        index_path = None
        if source.allow_patterns_overrides is None:
            index_path = os.path.join(folder, index)
        plan = compute_initial_placement(
            lambda: _load_router_weights(files, layout, index_path=index_path), layout
        )
        layout.owner.ep_weight_plan = plan
        loader.local_expert_ids = (
            plan.local_expert_ids(get_ep_group().rank_in_group)
            if loader.ep_filter_enabled
            else None
        )

    return loader._get_weights_iterator(source, on_resolved=prepare)
