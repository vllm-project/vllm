# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from datetime import timedelta

import torch
import torch.distributed as dist

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed.parallel_state import (
    destroy_model_parallel,
    ensure_model_parallel_initialized,
    get_dcp_group,
    get_pcp_group,
    resume_device_comms,
    suspend_device_comms,
)

from .eplb_utils import distributed_run, set_env_vars_and_device


def _check_context_groups(env, world_size):
    set_env_vars_and_device(env, timeout=timedelta(seconds=90))
    with set_current_vllm_config(VllmConfig()):
        ensure_model_parallel_initialized(1, 1, world_size, world_size)
        groups = [get_dcp_group(), get_pcp_group()]
        backends = [g.device_group._get_backend(torch.device("cuda")) for g in groups]
        initialized = [b._is_initialized() for b in backends]
        suspend_device_comms()
        resume_device_comms()
        assert [b._is_initialized() for b in backends] == initialized
        for step in (0, 1):
            for group in groups:
                data = torch.tensor([group.rank_in_group + step], device="cuda")
                dist.all_reduce(data, group=group.device_group)
                assert data.item() == 1 + 2 * step
            if not step:
                suspend_device_comms()
                suspend_device_comms()
                assert all(b.memory_stats()["suspended"] > 0 for b in backends)
                resume_device_comms()
                resume_device_comms()
                assert all(b.memory_stats()["suspended"] == 0 for b in backends)
        destroy_model_parallel()


def test_context_group_checkpoint():
    """Context collectives can leave c10d NCCL active alongside PyNCCL."""
    distributed_run(_check_context_groups, 2)
