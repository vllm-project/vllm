# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mamba selective_state_update launch configs as a TunableConfigTable."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

import torch

import vllm.envs as envs
from vllm.config.mamba import MambaBackendEnum
from vllm.logger import init_logger
from vllm.model_executor.layers.mamba.mamba_mixer2 import MambaMixer2
from vllm.model_executor.layers.mamba.ops.mamba_ssm import (
    has_static_ssm_configs,
    load_ssm_autotune_configs,
    save_ssm_configs,
)
from vllm.model_executor.layers.mamba.ops.ssu_tuning import (
    SSUShape,
    SSUTuningCase,
    ssu_scratch_bytes,
    tune_ssu_case,
)
from vllm.model_executor.warmup.triton_autotune import (
    Config,
    TunableConfigTable,
    TuningItem,
)
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_worker import Worker

logger = init_logger(__name__)


def discover_ssu_shapes(worker: Worker) -> set[SSUShape]:
    dtype = worker.model_config.dtype
    shapes: set[SSUShape] = set()
    for module in worker.get_model().modules():
        if not isinstance(module, MambaMixer2) or module.use_replayssm:
            continue
        nheads, headdim, dstate = module.get_state_shape()[1]
        ngroups = module.n_groups // module.tp_size
        state_dtype = module.get_state_dtype()[1]
        shapes.add(SSUShape(headdim, dstate, nheads, ngroups, dtype, state_dtype))
    return shapes


class MambaSSUConfigTable(TunableConfigTable):
    name = "mamba_ssu"

    def pending_items(self, worker: Worker) -> list[TuningItem]:
        if not current_platform.is_cuda_alike():
            return []
        if worker.vllm_config.mamba_config.backend != MambaBackendEnum.TRITON:
            return []
        max_num_seqs = worker.scheduler_config.max_num_seqs
        force = envs.VLLM_TRITON_AUTOTUNE_FORCE
        items = []
        for shape in discover_ssu_shapes(worker):
            # Static tables cover the shape; tuned tables may need more buckets.
            if not force and has_static_ssm_configs(*shape.cache_key):
                continue
            tuned = {} if force else load_ssm_autotune_configs(*shape.cache_key)
            for batch in shape.request_batches(max_num_seqs):
                if batch * shape.nheads not in tuned:
                    items.append(TuningItem(self.name, shape, batch))
        return items

    def tune(self, item: TuningItem) -> Config | None:
        shape = item.shape
        assert isinstance(shape, SSUShape)
        case = SSUTuningCase(
            shape=shape,
            batch=item.bucket,
            device=torch.device(current_platform.device_type),
            is_blackwell=current_platform.is_device_capability_family(100),
        )
        free_bytes, _ = torch.accelerator.get_memory_info()
        if ssu_scratch_bytes(case) > free_bytes // 2:
            logger.warning("Skipping Mamba SSU tuning for %s: low free memory.", item)
            return None
        return tune_ssu_case(case)

    def commit(self, results: dict[TuningItem, Config]) -> None:
        by_file: dict[tuple[int, int, str], dict[int, Config]] = defaultdict(dict)
        for item, config in results.items():
            shape = item.shape
            assert isinstance(shape, SSUShape)
            by_file[shape.cache_key][item.bucket * shape.nheads] = config
        for key, configs in by_file.items():
            merged = load_ssm_autotune_configs(*key) | configs
            path = save_ssm_configs(*key, merged)
            logger.info("Saved %d Mamba SSU configs to %s.", len(configs), path)
